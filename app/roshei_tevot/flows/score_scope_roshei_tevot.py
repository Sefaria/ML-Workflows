import json
import os
import shutil
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from roshei_tevot.steps.release import REPO, REVISION, load_release
from roshei_tevot.steps.scope import ShardScorer, compare, passes, read_jsonl_gz, set_precision, speed_up, write_jsonl_gz
from utils.gcs import blob_exists, download_blob_to_path, read_blob_text, upload_blob, write_blob_text
from utils.slack import notify_workflow_event, slack_notified_flow


WORKFLOW_NAME = "score-scope-roshei-tevot"
TEXT_PREFIX = "roshei-tevot/scope-text/v20261203"
RUNS_PREFIX = "roshei-tevot/scope-runs"


def shard_prefix(run_name: str, shard: str) -> str:
    return f"{RUNS_PREFIX}/{run_name}/shards/{shard.replace('.jsonl.gz', '')}"


def load_model(precision: str, cache_root: str, revision: str, query_batch: int):
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    set_precision(precision)
    rt, pkg, folder = load_release(device=device, revision=revision, cache_dir=cache_root)
    speed_up(pkg)
    pkg.predict.QUERY_BATCH = query_batch          # contexts per forward pass (the release's default, 16, is sized for CPU)
    name = torch.cuda.get_device_name(0) if device == "cuda" else "cpu"
    print(f"BeRTevot {REPO}@{revision[:10]} on {name}, precision {precision}, query batch {query_batch}, book tables {len(rt.book_tables.titles())}")
    return rt, device, name


def score_one(scorer: ShardScorer, bucket: str, text_prefix: str, shard: str, run_name: str, work_dir: str, max_sections: Optional[int]) -> dict:
    local = str(Path(work_dir) / shard)
    download_blob_to_path(bucket, f"{text_prefix}/{shard}", local)
    sections = read_jsonl_gz(local)
    if max_sections:
        sections = sections[:max_sections]
    records, vectors, stats = scorer.run(sections)
    import numpy as np

    out = Path(work_dir) / shard.replace(".jsonl.gz", "")
    out.mkdir(exist_ok=True)
    write_jsonl_gz(str(out / "tokens.jsonl.gz"), records)
    np.save(out / "qvecs.npy", vectors)
    stats = {"shard": shard, **stats, "qvec_shape": list(vectors.shape), "finished_at": datetime.now(timezone.utc).isoformat()}
    (out / "stats.json").write_text(json.dumps(stats, indent=1))
    prefix = shard_prefix(run_name, shard)
    for name in ("tokens.jsonl.gz", "qvecs.npy", "stats.json"):     # each object lands whole or not at all; _SUCCESS, written last, marks the shard done
        upload_blob(str(out / name), bucket, f"{prefix}/{name}")
    write_blob_text(bucket, f"{prefix}/_SUCCESS", stats["finished_at"])
    shutil.rmtree(out, ignore_errors=True)
    os.remove(local)
    return stats


@slack_notified_flow(workflow_name=WORKFLOW_NAME, log_prints=True)
def score_scope_roshei_tevot_flow(
    run_name: str,
    bucket: str = "sefaria-ml-models",
    text_prefix: str = TEXT_PREFIX,
    shards: Optional[list[str]] = None,
    max_shards: Optional[int] = None,
    max_sections: Optional[int] = None,
    precision: str = "fp16",
    query_batch: int = 128,
    chunk_tokens: int = 2048,
    revision: str = REVISION,
    cache_root: str = "/tmp/hf-cache",
    parity_run: Optional[str] = None,
) -> dict:
    """Run the pinned BeRTevot release over every shard of an exported text (export_scope.py in translation-engine) and write, per shard,
    tokens.jsonl.gz (one record per section with its tokens: senses, top_cosine, not_abbreviation_p, ...), qvecs.npy (float16 query vectors, row `q` of a
    token) and stats.json to gs://<bucket>/roshei-tevot/scope-runs/<run_name>/shards/<shard>/, then _SUCCESS. A shard with _SUCCESS is skipped, so a rerun
    (pretrain-supervisor after a spot eviction) continues. precision: fp16 (autocast), tf32 or fp32.
    parity_run: another run over the same shards; the summary then reports top-1 agreement and |delta not_abbreviation_p| against it."""
    t0 = time.time()
    manifest = json.loads(read_blob_text(bucket, f"{text_prefix}/manifest.json"))
    names = shards or [s["name"] for s in manifest["shards"]]
    if max_shards:
        names = names[:max_shards]
    rt, device, gpu = load_model(precision, cache_root, revision, query_batch)
    scorer = ShardScorer(rt, precision=precision, chunk_tokens=chunk_tokens, device=device)
    work_dir = tempfile.mkdtemp(dir="/tmp", prefix="rt-scope-")
    done, skipped, totals = [], 0, {"tokens": 0, "words": 0, "sections": 0, "seconds": 0.0}
    try:
        for k, shard in enumerate(names):
            if blob_exists(bucket, f"{shard_prefix(run_name, shard)}/_SUCCESS"):
                skipped += 1
                continue
            stats = score_one(scorer, bucket, text_prefix, shard, run_name, work_dir, max_sections)
            done.append(shard)
            for key in totals:
                totals[key] += stats[key]
            print(f"[{k + 1}/{len(names)}] {shard}: {stats['tokens']} tokens, {stats['words']} words, {stats['seconds']}s ({stats['tokens_per_second']} tokens/s)")
        summary = {"run_name": run_name, "release": f"{REPO}@{revision}", "text_prefix": text_prefix, "precision": precision, "query_batch": query_batch,
                   "device": gpu, "shards": len(names), "scored_now": len(done), "skipped_done": skipped, **totals,
                   "tokens_per_second": round(totals["tokens"] / max(totals["seconds"], 1e-9), 1), "wall_seconds": round(time.time() - t0, 1)}
        if parity_run:
            summary["parity"] = parity(bucket, run_name, parity_run, names, work_dir)
        write_blob_text(bucket, f"{RUNS_PREFIX}/{run_name}/summary-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')}.json", json.dumps(summary, indent=1))
        details = {k: summary[k] for k in ("run_name", "precision", "device", "shards", "scored_now", "skipped_done", "tokens", "tokens_per_second", "wall_seconds")}
        if parity_run:
            p = summary["parity"]
            details["parity"] = f"vs {parity_run}: top1 {p['top1_agreement']:.5f}, max |dNAP| {p['max_delta_nap']:.4f}, pass={p['pass']}"
        notify_workflow_event(workflow_name=WORKFLOW_NAME, title=f"{WORKFLOW_NAME} completed", status="completed", details=details)
        return summary
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)


def parity(bucket: str, run_a: str, run_b: str, names: list[str], work_dir: str) -> dict:
    a, b = [], []
    for shard in names:
        for run, into in ((run_a, a), (run_b, b)):
            local = str(Path(work_dir) / f"{run}-{shard}")
            download_blob_to_path(bucket, f"{shard_prefix(run, shard)}/tokens.jsonl.gz", local)
            into.extend(read_jsonl_gz(local))
    report = compare(a, b)
    report["pass"] = passes(report)
    print(f"parity vs {run_b}: {json.dumps({k: v for k, v in report.items() if k != 'worst'})}")
    return report
