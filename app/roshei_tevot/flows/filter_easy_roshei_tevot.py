import gzip
import json
import os
import shutil
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from prefect import task
from prefect.cache_policies import NO_CACHE

from roshei_tevot.steps.data import dataset_file, load_hebrew_names, load_lexicon
from roshei_tevot.steps.filtering import filter_train, write_filtered
from utils.gcs import blob_exists, copy_prefix, download_directory, upload_blob, write_blob_text
from utils.slack import notify_workflow_event, slack_notified_flow


WORKFLOW_NAME = "filter-easy-roshei-tevot"
TRAIN_FILE = "train.jsonl"
REPORT_FILE = "filter_report.json"
SCORES_FILE = "filter/scores.jsonl.gz"
SYNTHETIC_SOURCES = ["swapped", "geresh_swap"]


def split_gs(uri: str) -> tuple[str, str]:
    if not uri.startswith("gs://"):
        raise ValueError(f"expected a gs://bucket/prefix, not {uri!r}")
    bucket, _, prefix = uri[len("gs://"):].partition("/")
    return bucket, prefix.rstrip("/")


@task(log_prints=True, cache_policy=NO_CACHE)
def score_and_choose(source_dataset: str, model_dir: str, candidate_source: str, **settings) -> dict:
    import torch

    from roshei_tevot.steps.model import load_for_inference

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
    model, tokenizer, config = load_for_inference(model_dir, device)
    train_path = dataset_file(source_dataset, TRAIN_FILE)
    lexicon = load_lexicon(source_dataset) if candidate_source == "lexicon" else None
    result = filter_train(model, tokenizer, config, train_path, load_hebrew_names(source_dataset), device, candidate_source=candidate_source,
                          lexicon=lexicon, **settings)
    return {"train_path": train_path, **result}


@task(log_prints=True, cache_policy=NO_CACHE)
def write_output(source_dataset: str, output_dataset: str, train_path: str, drop_lines: list[int], records: list[dict], work_dir: str) -> dict:
    source_bucket, source_prefix = split_gs(source_dataset)
    out_bucket, out_prefix = split_gs(output_dataset)
    copied = copy_prefix(source_bucket, source_prefix, out_bucket, out_prefix, exclude={TRAIN_FILE})  # server-side: byte-identical
    local_train = str(Path(work_dir) / TRAIN_FILE)
    written = write_filtered(train_path, local_train, set(drop_lines))
    upload_blob(local_train, out_bucket, f"{out_prefix}/{TRAIN_FILE}")
    os.remove(local_train)
    local_scores = str(Path(work_dir) / "scores.jsonl.gz")
    with gzip.open(local_scores, "wt", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    upload_blob(local_scores, out_bucket, f"{out_prefix}/{SCORES_FILE}")
    print(f"copied {len(copied)} files unchanged; train.jsonl {written}")
    return {"copied_unchanged": copied, **written}


@slack_notified_flow(workflow_name=WORKFLOW_NAME, log_prints=True)
def filter_easy_roshei_tevot_flow(
    source_dataset: str,
    output_dataset: str,
    model_prefix: str,
    model_bucket: str = "sefaria-ml-models",
    drop_fraction: float = 0.5,
    margin: float = 3.0,
    min_rows_per_sense: int = 20,
    keep_sources: Optional[list[str]] = None,
    synthetic_sources: Optional[list[str]] = None,
    seed: int = 0,
    context_words: Optional[int] = None,
    max_length: Optional[int] = None,
    candidate_source: str = "dataset",
    min_candidates: int = 2,
    prior_weight: float = 0.0,
    batch_size: int = 512,
    num_workers: int = 6,
    max_rows: Optional[int] = None,
    run_name: Optional[str] = None,
) -> dict:
    """Write output_dataset = source_dataset with train.jsonl replaced by a copy that leaves out `drop_fraction` of the rows the model at
    gs://model_bucket/model_prefix scores right with a margin of at least `margin` (see roshei_tevot.steps.filtering), plus filter_report.json
    and filter/scores.jsonl.gz (one record per scored row). Every other file is copied unchanged. A finished output (filter_report.json
    present) is not redone. context_words / max_length default to the model's training settings. run_name is accepted so pretrain-supervisor
    can call this deployment; it is only recorded."""
    out_bucket, out_prefix = split_gs(output_dataset)
    if split_gs(source_dataset) == (out_bucket, out_prefix):
        raise ValueError("output_dataset must differ from source_dataset")
    if blob_exists(out_bucket, f"{out_prefix}/{REPORT_FILE}"):
        print(f"{output_dataset}/{REPORT_FILE} exists; nothing to do.")
        return {"status": "skipped", "output_dataset": output_dataset}
    started_at = datetime.now(timezone.utc).isoformat()
    work_dir = tempfile.mkdtemp(dir="/tmp", prefix="rt-filter-")
    try:
        model_dir = download_directory(model_bucket, model_prefix, str(Path(work_dir) / "model"))
        synthetic = synthetic_sources if synthetic_sources is not None else SYNTHETIC_SOURCES
        result = score_and_choose(source_dataset, model_dir, candidate_source, drop_fraction=drop_fraction, margin=margin,
                                  min_rows_per_sense=min_rows_per_sense, keep_sources=keep_sources or [], synthetic_sources=synthetic, seed=seed,
                                  context_words=context_words, max_length=max_length, min_candidates=min_candidates, prior_weight=prior_weight,
                                  batch_size=batch_size, num_workers=num_workers, max_rows=max_rows)
        output = write_output(source_dataset, output_dataset, result["train_path"], result["drop_lines"], result["records"], work_dir)
        report = {"status": "success", "run_name": run_name, "started_at": started_at, "finished_at": datetime.now(timezone.utc).isoformat(),
                  "source_dataset": source_dataset, "output_dataset": output_dataset, "model": f"gs://{model_bucket}/{model_prefix}",
                  "parameters": {"drop_fraction": drop_fraction, "margin": margin, "min_rows_per_sense": min_rows_per_sense,
                                 "keep_sources": keep_sources or [], "synthetic_sources": synthetic,
                                 "seed": seed, "candidate_source": candidate_source, "min_candidates": min_candidates, "prior_weight": prior_weight,
                                 "batch_size": batch_size, "num_workers": num_workers, "max_rows": max_rows},
                  **result["report"], "output": output}
        write_blob_text(out_bucket, f"{out_prefix}/{REPORT_FILE}", json.dumps(report, ensure_ascii=False, indent=2, default=str))  # last: marks the output done
        r = result["report"]
        notify_workflow_event(workflow_name=WORKFLOW_NAME, title=f"{WORKFLOW_NAME} completed", status="completed",
                              details={"output_dataset": output_dataset, "rows_scored": r["rows_scored"], "top1": f"{r['top1']:.4f}",
                                       "easy": r["easy"], "dropped": r["dropped"], "lines_written": output["lines_written"],
                                       "rows_per_second": r["rows_per_second"]})
        return {k: report[k] for k in ("status", "output_dataset", "rows_scored", "easy", "dropped")}
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)
