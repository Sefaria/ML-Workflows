"""The LLM half of Yonadav's quotation finder (Dicta fuzzy search -> Sonnet picks up to MAX_PICKS
source books from a grounded menu -> Sonnet yes/no judge per surviving candidate), via Anthropic's
Message Batches API instead of synchronous calls (Noah, 2026-12-17: sync calls cost 2x a batch run).

This module is intentionally Django/Sefaria-free. The Dicta retrieval + ref/title resolution half of
the pipeline needs Sefaria's model layer (Ref, library) to validate Dicta's raw match URLs and resolve
book titles/categories for the menu -- a dependency this image does not have (no Django, no MongoDB) and
has no business adding just for this. That half runs where Sefaria-Project already runs (see
Sefaria/translation-engine, experiments/text_matching/quotation_coverage/enrich_batch_candidates.py),
producing a GCS-staged JSONL where each record already carries menu_items/cand_keys/candidates as plain
JSON. This module only builds prompts from that data and talks to Anthropic + GCS.

Source algorithm: Sefaria/translation-engine, experiments/text_matching/quotation_coverage
(multi_pick_binary.py / fuzzy_first_binary.py / menu_guided_binary.py, merged to main at 0ae5aa5).
"""
import hashlib
import re
import time

import anthropic

MODEL = "claude-sonnet-5-5"
MAX_PICKS = 3
JUDGE_BATCH_SIZE = 15
COST_IN_PER_M = 3.0
COST_OUT_PER_M = 15.0

SYSTEM_MENU_MULTI = f"""You will be shown a passage of rabbinic/Hebrew text where a citation has been \
redacted (replaced with "[...]"), context about the citing work, and a MENU of book/work titles that a \
textual similarity search has already found plausible matches in for this exact passage. This menu is \
a grounded prior: these are the only works worth guessing from, since a search already found candidate \
text in each of them. "Tanakh" as a menu item covers ANY book of the Bible -- pick it whenever the \
quote is biblical, regardless of which specific book.

Read the passage and context, then pick UP TO {MAX_PICKS} menu items that could plausibly be the true \
source of the redacted citation, ranked most-likely first. Only list more than one when you are \
genuinely unsure between them -- if one menu item is clearly correct, list just that one. Consider the \
passage's content/subject matter against each menu item's nature (e.g. a specific Talmud tractate's \
subject matter, a specific Midrash volume's base text). The menu can contain several entries about the \
same tractate/topic at different textual layers (Mishnah vs. Tosefta vs. Talmud Bavli vs. a commentary) \
-- these are different works, not duplicates, so pick the specific one(s) that actually fit.

Self-reference check: if the surviving (non-redacted) text around "[...]" contains "לעיל", "לקמן", or a \
bare chapter/section number with NO named work, prefer a menu item matching the citing work's own base \
text / tractate given in the context below. Do NOT treat "שם" or "התם" ("there") as a self-reference cue \
by themselves -- these commonly point to a specific OTHER well-known place in classical usage, not back \
to the citing work's own text, so weigh them as you would any other candidate rather than defaulting to \
self-reference.

Output ONLY the menu items you pick, one per line, each copied EXACTLY as it appears in the menu, most \
likely first (or a single line "UNKNOWN" if none of the menu items plausibly fit), nothing else."""

SYSTEM_BINARY = """You will be shown a passage of rabbinic/Hebrew text where a citation has been \
redacted (replaced with "[...]"), context about the citing work, and a NUMBERED list of candidate \
source passages retrieved by a textual similarity search. For EACH numbered candidate, independently \
decide: is THIS SPECIFIC candidate what the redacted citation is quoting or closely paraphrasing? \
Judge every candidate on its own merits -- do not compare candidates to each other or assume only one \
can be right. More than one could genuinely be YES (e.g. duplicate/parallel passages), or none at all.

IMPORTANT self-reference check: if the surviving (non-redacted) text around "[...]" contains a \
visible self-referential cue -- "לעיל", "לקמן", "שם", or a bare chapter/section number with no named \
work -- prefer candidates that fall within the base text / citing work's own tractate given in the \
context below. Do NOT assume self-reference without a visible cue in the surviving text.

Output EXACTLY one line per candidate, in order, nothing else:
<number>: YES
or
<number>: NO"""


def build_context_block(rec):
    lines = [f"Citing work: {rec['citing_title']}", f"Citing location (Sefaria ref): {rec['tref']}"]
    cats = rec.get("citing_categories") or []
    if cats:
        lines.append(f"Citing work's category: {' > '.join(cats)}")
    bases = rec.get("citing_base_text_titles") or []
    if bases:
        lines.append(f"Base text (what this work comments on): {', '.join(bases)}")
    return "\n".join(lines)


def _cost(usage):
    return usage.input_tokens / 1e6 * COST_IN_PER_M + usage.output_tokens / 1e6 * COST_OUT_PER_M


def _cid(*parts):
    """Batches API custom_id must match ^[a-zA-Z0-9_-]{1,64}$ -- trefs have spaces/colons/commas."""
    return hashlib.sha1("\x00".join(parts).encode()).hexdigest()


def submit_and_wait(client: anthropic.Anthropic, requests: list, label: str, poll_seconds: int = 30,
                     existing_batch_id: str | None = None):
    """requests: [{"custom_id", "params"}]. If existing_batch_id is given, resumes polling that batch
    instead of submitting a new one (so a killed/restarted flow run doesn't double-pay for the LLM
    calls -- the caller is expected to checkpoint the returned batch id right after submission).
    Returns (batch_id, {custom_id: anthropic.types.Message | None})."""
    if not requests and not existing_batch_id:
        return None, {}
    if existing_batch_id:
        batch = client.messages.batches.retrieve(existing_batch_id)
        print(f"[{label}] resuming batch {batch.id} ({batch.processing_status})", flush=True)
    else:
        batch = client.messages.batches.create(requests=requests)
        print(f"[{label}] submitted batch {batch.id} ({len(requests)} requests)", flush=True)
    while True:
        batch = client.messages.batches.retrieve(batch.id)
        print(f"[{label}] {batch.id}: {batch.processing_status} "
              f"({batch.request_counts.succeeded} succeeded, {batch.request_counts.errored} errored)",
              flush=True)
        if batch.processing_status != "in_progress":
            break
        time.sleep(poll_seconds)
    out, failed = {}, []
    for entry in client.messages.batches.results(batch.id):
        if entry.result.type == "succeeded":
            out[entry.custom_id] = entry.result.message
        else:
            out[entry.custom_id] = None
            detail = getattr(entry.result, "error", None)
            detail = getattr(detail, "error", detail)  # ErrorResponse.error is the typed error
            failed.append((entry.custom_id, entry.result.type, detail))
    if failed:
        print(f"[{label}] {len(failed)}/{len(out)} requests did not succeed:", flush=True)
        for custom_id, result_type, detail in failed[:20]:
            print(f"[{label}]   {custom_id}: {result_type} - {detail}", flush=True)
        if len(failed) > 20:
            print(f"[{label}]   ... and {len(failed) - 20} more", flush=True)
    return batch.id, out


def build_menu_requests(records):
    """records: enriched JSONL rows (tref, redacted_text, citing_title, citing_categories,
    citing_base_text_titles, menu_items, cand_keys, candidates) from enrich_batch_candidates.py.
    -> [{"custom_id", "params"}], skipping records with no menu items."""
    requests = []
    for rec in records:
        if not rec.get("menu_items"):
            continue
        ctx = build_context_block(rec)
        menu_block = "\n".join(f"- {m}" for m in rec["menu_items"])
        user = (f"{ctx}\n\nMenu (candidate source works, found by a prior search):\n{menu_block}"
                f"\n\nPassage (citation redacted):\n{rec['redacted_text']}")
        requests.append({"custom_id": _cid("menu", rec["tref"]),
                          "params": {"model": MODEL, "max_tokens": 1024, "system": SYSTEM_MENU_MULTI,
                                     "messages": [{"role": "user", "content": user}]}})
    return requests


def parse_menu_results(records, results):
    """-> {tref: (picks, cost_usd)}"""
    out = {}
    for rec in records:
        if not rec.get("menu_items"):
            continue
        tref = rec["tref"]
        msg = results.get(_cid("menu", tref))
        if msg is None:
            out[tref] = ([], 0.0)
            continue
        text = "".join(b.text for b in msg.content if b.type == "text").strip()
        menu_set = set(rec["menu_items"])
        picks = []
        for line in text.splitlines():
            cleaned = line.strip().replace("**", "").lstrip("*-#>0123456789. ").strip()
            if cleaned in menu_set and cleaned not in picks:
                picks.append(cleaned)
            if len(picks) >= MAX_PICKS:
                break
        out[tref] = (picks, _cost(msg.usage))
    return out


def build_judge_requests(records, menu_results):
    """-> ([{"custom_id", "params"}], {tref: filtered_candidates})"""
    requests, filtered_by_tref = [], {}
    for rec in records:
        tref = rec["tref"]
        if tref not in menu_results:
            continue
        picks, _ = menu_results[tref]
        picked_set = set(picks)
        cand_keys = rec.get("cand_keys") or []
        cands = rec.get("candidates") or []
        filtered = [c for c, key in zip(cands, cand_keys) if key in picked_set]
        filtered_by_tref[tref] = filtered
        ctx = build_context_block(rec)
        for start in range(0, len(filtered), JUDGE_BATCH_SIZE):
            batch = filtered[start:start + JUDGE_BATCH_SIZE]
            numbered = "\n\n".join(f"{i+1}) {c['resolved_ref']}\n{c['preview']}" for i, c in enumerate(batch))
            user = f"{ctx}\n\nPassage (citation redacted):\n{rec['redacted_text']}\n\nCandidates:\n{numbered}"
            requests.append({"custom_id": _cid("judge", tref, str(start)),
                              "params": {"model": MODEL, "max_tokens": 1024, "system": SYSTEM_BINARY,
                                         "messages": [{"role": "user", "content": user}]}})
    return requests, filtered_by_tref


def parse_judge_results(filtered_by_tref, results):
    """-> {tref: {"filtered": [...], "verdicts": {idx: bool}, "cost_usd": float}}"""
    out = {}
    for tref, filtered in filtered_by_tref.items():
        verdicts, cost = {}, 0.0
        for start in range(0, len(filtered), JUDGE_BATCH_SIZE):
            msg = results.get(_cid("judge", tref, str(start)))
            if msg is None:
                continue
            cost += _cost(msg.usage)
            text = "".join(b.text for b in msg.content if b.type == "text")
            for m in re.finditer(r"(\d+)\s*:\s*(YES|NO)", text, re.IGNORECASE):
                verdicts[start + int(m.group(1)) - 1] = m.group(2).upper() == "YES"
        out[tref] = {"filtered": filtered, "verdicts": verdicts, "cost_usd": cost}
    return out


def assemble_results(records, menu_results, judge_results):
    """-> one dict per input record: {"tref", "n_candidates", "n_filtered", "yes_refs", "n_yes",
    "cost_usd", "judgments": [{"resolved_ref", "stage", "dicta_score", "judge_verdict"}, ...]} where
    "judgments" covers EVERY candidate considered -- menu_excluded / judge_rejected / accepted -- not
    just the final accepted set, so a later read can tell why any given candidate didn't make it."""
    out = []
    for rec in records:
        tref = rec["tref"]
        cands = rec.get("candidates") or []
        cand_keys = rec.get("cand_keys") or []
        picks, menu_cost = menu_results.get(tref, ([], 0.0))
        picked_set = set(picks)
        judge_info = judge_results.get(tref, {"filtered": [], "verdicts": {}, "cost_usd": 0.0})

        judgments, yes_refs = [], []
        for i, c in enumerate(cands):
            key = cand_keys[i] if i < len(cand_keys) else None
            if key not in picked_set:
                judgments.append({"resolved_ref": c["resolved_ref"], "stage": "menu_excluded",
                                   "dicta_score": c["score"], "judge_verdict": None})
        for i, c in enumerate(judge_info["filtered"]):
            verdict = judge_info["verdicts"].get(i)
            stage = "accepted" if verdict else "judge_rejected"
            judgments.append({"resolved_ref": c["resolved_ref"], "stage": stage,
                               "dicta_score": c["score"], "judge_verdict": verdict})
            if verdict:
                yes_refs.append(c["resolved_ref"])

        out.append({
            "tref": tref, "n_candidates": len(cands), "n_filtered": len(judge_info["filtered"]),
            "yes_refs": yes_refs, "n_yes": len(yes_refs),
            "cost_usd": round(menu_cost + judge_info["cost_usd"], 5),
            "judgments": judgments,
        })
    return out
