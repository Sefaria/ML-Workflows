import json
import shutil
import tempfile
from pathlib import Path
from typing import Optional

from prefect import task

from allusion_detection.steps.data import GCS_DATASET, PairDataset, load_rows
from allusion_detection.steps.evaluation import classification_metrics
from allusion_detection.steps.model import load_for_inference
from utils.gcs import download_directory, write_blob_text
from utils.slack import notify_workflow_event, slack_notified_flow

WORKFLOW_NAME = "evaluate-allusion-classifier"
MISCLASSIFIED_SAMPLE = 200


@task(log_prints=True)
def fetch_model(bucket: str, prefix: str, work_dir: str) -> str:
    return download_directory(bucket, prefix, str(Path(work_dir) / "model"))


@task(log_prints=True)
def evaluate_model(model_path: str, dataset_repo: str, max_length: int, max_rows: Optional[int]) -> dict:
    import numpy as np
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, tokenizer, id2label, config = load_for_inference(model_path, device)
    rows = load_rows("test", dataset_repo, max_rows)
    dataset = PairDataset(rows, tokenizer, config.get("max_length", max_length))

    preds = []
    with torch.no_grad():
        for start in range(0, len(dataset), 32):
            batch = [dataset[i] for i in range(start, min(start + 32, len(dataset)))]
            width = max(len(r["input_ids"]) for r in batch)
            input_ids = torch.full((len(batch), width), tokenizer.pad_token_id, dtype=torch.long)
            attention = torch.zeros((len(batch), width), dtype=torch.long)
            for r, row in enumerate(batch):
                n = len(row["input_ids"])
                input_ids[r, :n] = torch.tensor(row["input_ids"])
                attention[r, :n] = torch.tensor(row["attention_mask"])
            logits = model(input_ids=input_ids.to(device), attention_mask=attention.to(device)).logits.float()
            preds.extend(logits.argmax(-1).cpu().tolist())

    labels = [row["label"] for row in rows]
    report = classification_metrics(np.array(preds), np.array(labels), len(id2label), id2label)
    report["misclassified_sample"] = [
        {"title": row["title"], "chapter": row["chapter"], "verse": row["verse"], "source_ref": row["source_ref"],
         "gold": id2label[row["label"]], "predicted": id2label[p]}
        for row, p in zip(rows, preds) if row["label"] != p
    ][:MISCLASSIFIED_SAMPLE]
    print(f"test macro_f1={report['macro_f1']:.3f} accuracy={report['accuracy']:.3f} "
          f"(misclassified {len(report['misclassified_sample'])}+ of {len(rows)} rows)")
    return report


@slack_notified_flow(workflow_name=WORKFLOW_NAME, log_prints=True)
def evaluate_allusion_classifier_flow(
    model_bucket: str,
    model_prefix: str,
    report_bucket: str,
    report_blob: str,
    dataset_repo: str = GCS_DATASET,
    max_length: int = 512,
    max_rows: Optional[int] = None,
) -> None:
    """Runs a trained allusion classifier (model_prefix: a run's `final/` directory) over the held-out test split,
    reporting macro-F1, per-class precision/recall/F1, a confusion matrix, and up to 200 misclassified examples
    (with Sefaria ref provenance) for a hand audit."""
    work_dir = tempfile.mkdtemp(dir="/tmp", prefix="allusion-classifier-eval-")
    try:
        model_path = fetch_model(model_bucket, model_prefix, work_dir)
        report = evaluate_model(model_path, dataset_repo, max_length, max_rows)
        write_blob_text(report_bucket, report_blob, json.dumps(report, ensure_ascii=False, indent=2, default=str))
        notify_workflow_event(workflow_name=WORKFLOW_NAME, title=f"{WORKFLOW_NAME} completed", status="completed",
                              details={"report": f"gs://{report_bucket}/{report_blob}", "macro_f1": round(report["macro_f1"], 3),
                                       "accuracy": round(report["accuracy"], 3)})
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)
