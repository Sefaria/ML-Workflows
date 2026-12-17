"""Run Yonadav's quotation finder's LLM stages (menu-guess, then binary judge; see
quotation_detection/steps/pipeline.py for why this flow is Django/Sefaria-free) over a batch of
passages pre-enriched with Dicta candidates, via Anthropic's Message Batches API (half the cost of
synchronous calls, at the cost of async turnaround -- minutes to hours instead of seconds).

Input: a GCS JSONL blob built by Sefaria/translation-engine's enrich_batch_candidates.py (each record:
tref, citing_title, redacted_text, citing_categories, citing_base_text_titles, candidates, menu_items,
cand_keys). Output: a GCS JSONL blob, one row per input record, each with a FULL "judgments" list
covering every candidate considered (menu_excluded / judge_rejected / accepted), not just the final
accepted set -- see steps/pipeline.py:assemble_results.

Checkpointed at the batch-submission level: the menu and judge Anthropic batch ids are saved to GCS
right after submission, so a killed/restarted flow run resumes polling the existing batch instead of
re-submitting (re-submitting would double the LLM spend, not just waste time).
"""
import json
import os
import tempfile

import anthropic
from prefect import task

from quotation_detection.steps.pipeline import (
    assemble_results, build_judge_requests, build_menu_requests, parse_judge_results,
    parse_menu_results, submit_and_wait,
)
from utils.gcs import blob_exists, download_blob, read_blob_text, upload_blob, write_blob_text
from utils.slack import SlackProgressReporter, slack_notified_flow


def _checkpoint_blob(dest_bucket: str, run_tag: str, name: str) -> str:
    return f"quotation-detection/output/.checkpoints/{run_tag}/{name}"


def _load_batch_id(bucket: str, blob_path: str) -> str | None:
    if not blob_exists(bucket, blob_path):
        return None
    return json.loads(read_blob_text(bucket, blob_path))["batch_id"]


def _save_batch_id(bucket: str, blob_path: str, batch_id: str) -> None:
    write_blob_text(bucket, blob_path, json.dumps({"batch_id": batch_id}))


@task(log_prints=True)
def download_records(bucket: str, blob_path: str) -> list:
    local_path = download_blob(bucket, blob_path)
    with open(local_path, encoding="utf-8") as f:
        records = [json.loads(line) for line in f if line.strip()]
    os.remove(local_path)
    n_with_candidates = sum(1 for r in records if r.get("candidates"))
    print(f"downloaded {len(records)} records from gs://{bucket}/{blob_path} "
          f"({n_with_candidates} have candidates, {len(records) - n_with_candidates} do not)", flush=True)
    return records


@task(log_prints=True)
def run_menu_stage(records: list, dest_bucket: str, run_tag: str) -> dict:
    client = anthropic.Anthropic()
    ckpt = _checkpoint_blob(dest_bucket, run_tag, "menu_batch_id.json")
    existing = _load_batch_id(dest_bucket, ckpt)
    requests = [] if existing else build_menu_requests(records)
    if not existing:
        print(f"[menu] {len(requests)}/{len(records)} records have menu items "
              f"({len(records) - len(requests)} have no Dicta candidates, skipped)", flush=True)
    if not existing and requests:
        batch = client.messages.batches.create(requests=requests)
        _save_batch_id(dest_bucket, ckpt, batch.id)
        existing = batch.id
        print(f"[menu] submitted batch {batch.id} ({len(requests)} requests), checkpointed", flush=True)
    _, results = submit_and_wait(client, [], "menu", existing_batch_id=existing)
    return parse_menu_results(records, results)


@task(log_prints=True)
def run_judge_stage(records: list, menu_results: dict, dest_bucket: str, run_tag: str) -> dict:
    client = anthropic.Anthropic()
    requests, filtered_by_tref = build_judge_requests(records, menu_results)
    ckpt = _checkpoint_blob(dest_bucket, run_tag, "judge_batch_id.json")
    existing = _load_batch_id(dest_bucket, ckpt)
    if not existing:
        n_passages_with_cands = sum(1 for cands in filtered_by_tref.values() if cands)
        print(f"[judge] {len(requests)} judge requests across {n_passages_with_cands} passages "
              f"(of {len(filtered_by_tref)} that reached the menu stage)", flush=True)
    if not existing and requests:
        batch = client.messages.batches.create(requests=requests)
        _save_batch_id(dest_bucket, ckpt, batch.id)
        existing = batch.id
        print(f"[judge] submitted batch {batch.id} ({len(requests)} requests), checkpointed", flush=True)
    _, results = submit_and_wait(client, [], "judge", existing_batch_id=existing)
    return parse_judge_results(filtered_by_tref, results)


@task(log_prints=True)
def upload_results(rows: list, dest_bucket: str, dest_blob: str) -> str:
    with tempfile.NamedTemporaryFile(mode="w", delete=False, suffix=".jsonl", encoding="utf-8") as tmp:
        for row in rows:
            tmp.write(json.dumps(row, ensure_ascii=False) + "\n")
        tmp_path = tmp.name
    upload_blob(tmp_path, dest_bucket, dest_blob)
    os.remove(tmp_path)
    return f"gs://{dest_bucket}/{dest_blob}"


@slack_notified_flow(workflow_name="run-quotation-finder", log_prints=True)
def run_quotation_finder_flow(
    data_bucket: str = "sefaria-ml-models",
    candidates_blob: str = "quotation-detection/data/berakhot_batch_candidates.jsonl",
    dest_bucket: str = "sefaria-ml-models",
    dest_blob: str = "quotation-detection/output/berakhot_batch_results.jsonl",
    run_tag: str = "berakhot",
) -> None:
    records = download_records(data_bucket, candidates_blob)
    reporter = SlackProgressReporter(workflow_name="run-quotation-finder", total_units=len(records),
                                      unit_label="passages")
    reporter.notify_start({"candidates_blob": candidates_blob, "dest_blob": dest_blob})
    try:
        menu_results = run_menu_stage(records, dest_bucket, run_tag)
        judge_results = run_judge_stage(records, menu_results, dest_bucket, run_tag)
        rows = assemble_results(records, menu_results, judge_results)
        dest_uri = upload_results(rows, dest_bucket, dest_blob)
    except Exception as exc:
        reporter.notify_failure(exc, {"candidates_blob": candidates_blob})
        raise
    total_cost = round(sum(r["cost_usd"] for r in rows), 2)
    n_with_hit = sum(1 for r in rows if r["n_yes"])
    reporter.notify_success({"dest": dest_uri, "total_cost_usd": total_cost,
                              "passages_with_a_match": f"{n_with_hit}/{len(rows)}"})
