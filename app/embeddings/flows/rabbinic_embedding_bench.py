"""Run the Rabbinic Embedding Benchmark (HF Space Sefaria/Rabbinic-Embedding-Bench) on a GPU for models too large for the Space's CPU.

The Space's own models.py and evaluation.py are downloaded at a pinned revision and called directly, so results are computed the same
way as the leaderboard's. Results are written to GCS only: publishing to Sefaria/Rabbinic-Embedding-Leaderboard is a separate, manual
step after someone has reviewed them (the pods have no Hugging Face token).
"""

import importlib.util
import json
import os
import shutil
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from prefect import task

from utils.gcs import write_blob_text
from utils.slack import notify_workflow_event, slack_notified_flow


WORKFLOW_NAME = "rabbinic-embedding-bench"
SPACE_REPO = "Sefaria/Rabbinic-Embedding-Bench"
BENCHMARK_DATASET = "Sefaria/Rabbinic-Hebrew-English-Pairs"


def load_space_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@task(log_prints=True)
def ensure_sentence_transformers(version: Optional[str]) -> str:
    """Models saved with sentence-transformers 5.7+ name their modules `sentence_transformers.base.modules...`, which the image's
    5.1.2 cannot import. Install the requested version into this pod only (before anything imports it), so other flows keep 5.1.2.
    5.7.0 works with the image's transformers 4.57.6 and torch 2.6, and still loads models saved in the old layout."""
    import subprocess
    import sys
    from importlib.metadata import version as installed_version

    current = installed_version("sentence-transformers")
    if version and current != version:
        print(f"Installing sentence-transformers=={version} (image has {current})")
        subprocess.run([sys.executable, "-m", "pip", "install", "--no-cache-dir", "--no-deps", f"sentence-transformers=={version}"],
                       check=True)
        current = installed_version("sentence-transformers")
    return current


@task(log_prints=True)
def fetch_space_code(space_revision: str, work_dir: str) -> dict:
    from huggingface_hub import snapshot_download

    path = Path(snapshot_download(repo_id=SPACE_REPO, repo_type="space", revision=space_revision,
                                  allow_patterns=["models.py", "evaluation.py"], local_dir=str(Path(work_dir) / "space")))
    print(f"Space code at {SPACE_REPO}@{space_revision}: {sorted(p.name for p in path.glob('*.py'))}")
    return {"models": str(path / "models.py"), "evaluation": str(path / "evaluation.py")}


@task(log_prints=True)
def load_benchmark(dataset_revision: str, max_pairs: Optional[int]) -> list[dict]:
    from datasets import load_dataset

    # Same call as the Space's data_loader.load_benchmark_dataset, pinned to a revision.
    pairs = load_dataset(BENCHMARK_DATASET, split="train", revision=dataset_revision).to_list()
    if max_pairs:
        pairs = pairs[:max_pairs]
    print(f"Loaded {len(pairs)} pairs from {BENCHMARK_DATASET}@{dataset_revision}")
    return pairs


def model_info(model_id: str) -> dict:
    from huggingface_hub import HfApi

    info = HfApi().model_info(model_id, files_metadata=True)
    return {"sha": info.sha, "size_bytes": sum(s.size or 0 for s in info.siblings or []),
            "license": getattr(info.card_data, "license", None)}


@task(log_prints=True)
def evaluate_one(model_id: str, space_code: dict, pairs: list[dict], batch_size: int, hf_home: str, device: str = "cuda") -> dict:
    import gc

    import torch
    from huggingface_hub import snapshot_download
    from sentence_transformers import SentenceTransformer

    # Older sentence-transformers (the image's 5.1.2) lacks this method, which the Space's models.py calls.
    if not hasattr(SentenceTransformer, "get_embedding_dimension"):
        SentenceTransformer.get_embedding_dimension = SentenceTransformer.get_sentence_embedding_dimension

    space_models = load_space_module("reb_models", Path(space_code["models"]))
    space_eval = load_space_module("reb_evaluation", Path(space_code["evaluation"]))

    info = model_info(model_id)
    # Load from a local snapshot at the resolved commit, so a push to the repo mid-run cannot change what is measured.
    local = snapshot_download(model_id, revision=info["sha"], cache_dir=str(Path(hf_home) / "hub"),
                              local_dir=str(Path(hf_home) / "models" / model_id.replace("/", "__")))
    if model_id in space_models.CURATED_MODELS:
        raise ValueError(f"{model_id} is curated in the Space (custom prefixes); evaluate it by id there, not from a local path")
    print(f"{model_id}@{info['sha']} ({info['size_bytes'] / 1e9:.1f} GB)")

    # Keep each pair's rank (0 = correct translation ranked first) for subset analysis, by wrapping the Space's metric function.
    captured = {}
    original_metrics = space_eval.compute_retrieval_metrics

    def capture_ranks(similarity_matrix, *args, **kwargs):
        import numpy as np

        true_scores = np.diag(similarity_matrix)
        captured["ranks"] = (similarity_matrix > true_scores[:, None]).sum(axis=1).tolist()
        return original_metrics(similarity_matrix, *args, **kwargs)

    space_eval.compute_retrieval_metrics = capture_ranks

    started = time.time()
    model = space_models.EmbeddingModel(local, device=device)
    loaded = time.time()
    results = space_eval.evaluate_model(model, pairs, batch_size=batch_size)
    finished = time.time()

    entry = results.to_dict()
    # Same id and display name the Space would write for a custom model loaded by id.
    entry["model_id"] = model_id
    entry["model_name"] = model_id.split("/")[-1]
    entry["timestamp"] = datetime.now().isoformat()
    run = {
        "model_sha": info["sha"],
        "model_license": info["license"],
        "dtype": str(next(model.model.parameters()).dtype),
        "max_seq_length": model.model.max_seq_length,
        "embedding_dim": model.embedding_dim,
        "gpu": torch.cuda.get_device_name(0) if device == "cuda" else device,
        "load_seconds": round(loaded - started, 1),
        "eval_seconds": round(finished - loaded, 1),
        "peak_gpu_gb": round(torch.cuda.max_memory_allocated() / 1e9, 1) if device == "cuda" else None,
    }
    print(f"{model_id}: R@1={entry['recall_at_1']:.4f} MRR={entry['mrr']:.4f} R@5={entry['recall_at_5']:.4f} "
          f"R@10={entry['recall_at_10']:.4f} | {run}")

    del model
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    shutil.rmtree(local, ignore_errors=True)
    # The Space ranks with argsort, so ties can break differently from this strict count; ties between float embeddings are rare.
    pair_ranks = {pair["ref"]: rank for pair, rank in zip(pairs, captured.get("ranks", []))}
    return {"entry": entry, "run": run, "pair_ranks": pair_ranks}


@slack_notified_flow(workflow_name=WORKFLOW_NAME, log_prints=True)
def rabbinic_embedding_bench_flow(
    model_ids: list[str],
    report_bucket: str,
    report_prefix: str,
    space_revision: str,
    dataset_revision: str,
    batch_size: int = 32,
    max_pairs: Optional[int] = None,
    hf_home: str = "/tmp/huggingface",
    sentence_transformers_version: Optional[str] = "5.7.0",
) -> None:
    """Evaluate each model (one at a time, freeing GPU memory in between) and write `<report_prefix>/<run>/results.json`: one
    leaderboard-shaped `entry` per model plus `run` details (model commit, dtype, GPU, timings). A model that fails is recorded with
    its error and the rest still run. Put a model that is already on the leaderboard first as a control: its entry should match."""
    os.environ.setdefault("HF_HOME", hf_home)
    work_dir = tempfile.mkdtemp(dir="/tmp", prefix="reb-")
    run_name = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    blob = f"{report_prefix.rstrip('/')}/{run_name}/results.json"
    try:
        st_version = ensure_sentence_transformers(sentence_transformers_version)
        space_code = fetch_space_code(space_revision, work_dir)
        pairs = load_benchmark(dataset_revision, max_pairs)
        report = {"space": f"{SPACE_REPO}@{space_revision}", "dataset": f"{BENCHMARK_DATASET}@{dataset_revision}",
                  "num_pairs": len(pairs), "batch_size": batch_size,
                  "sentence_transformers": st_version, "results": {}, "errors": {}}
        for model_id in model_ids:
            try:
                report["results"][model_id] = evaluate_one(model_id, space_code, pairs, batch_size, hf_home)
            except Exception as exc:  # keep going: one broken model should not lose the others' results
                print(f"{model_id} failed: {type(exc).__name__}: {exc}")
                report["errors"][model_id] = f"{type(exc).__name__}: {exc}"
            # Written after every model, so a spot eviction keeps what finished.
            write_blob_text(report_bucket, blob, json.dumps(report, ensure_ascii=False, indent=2, default=str))
        notify_workflow_event(workflow_name=WORKFLOW_NAME, title=f"{WORKFLOW_NAME} completed", status="completed",
                              details={"report": f"gs://{report_bucket}/{blob}",
                                       **{m.split("/")[-1]: round(r["entry"]["recall_at_1"], 4) for m, r in report["results"].items()},
                                       **({"failed": ", ".join(report["errors"])} if report["errors"] else {})})
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)
