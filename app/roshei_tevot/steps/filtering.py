"""Leave out a share of the training rows a trained model already gets right easily, for a harder variant of a dataset.

A row is scored the way training sees it: the same candidate attachment (`attach_candidates`, training=True), so its candidates are the key's
sense classes plus the gold reading when no class matches. Rows with fewer than two candidates (training drops them, except one-candidate
numbers, which have no choice to score) are never touched. For each scored row the margin is the gold class's score minus the best other
class's score, in the model's own units (siamese: logit_scale * cosine; cross: the head's logit), plus `prior_weight * log(1 + train count)`
when a prior is asked for. A row is correct when the margin is positive and easy when it is at least `margin`.

Drops are drawn at random among the easy rows whose source is not protected, `drop_fraction` of them, never taking a (key, sense class)
below `min_rows_per_sense` training rows. The output train.jsonl is the source file's lines minus the dropped ones, byte for byte.
"""
import json
import random
import time
from collections import Counter, defaultdict
from typing import Iterable, Optional

import numpy as np
import torch
from torch.utils.data import DataLoader

from .data import _query, attach_candidates, encode_texts, prepare_row
from .encoding import collate_queries
from .index import prior
from .vendor.spelling import same_expansion

MARGIN_EDGES = (-20.0, -10.0, -5.0, -3.0, -2.0, -1.0, 0.0, 0.5, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 15.0, 20.0, 30.0)
ALTERNATIVE_MARGINS = (0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0)
LINE_FIELD = "_line"


class _QueryBatches:
    """Collate function for a DataLoader: tokenizes a batch of rows in the worker, so tokenization runs beside the GPU."""

    def __init__(self, tokenizer, rows: list[dict], max_length: int, context_words: int):
        self.tokenizer, self.rows, self.max_length, self.context_words = tokenizer, rows, max_length, context_words

    def __call__(self, indices: list[int]) -> tuple[list[int], dict]:
        encodings = [_query(self.tokenizer, self.rows[i], self.max_length, self.context_words) for i in indices]
        return indices, collate_queries(self.tokenizer, encodings)


def siamese_scores(model, tokenizer, rows: list[dict], device: str, logit_scale: float, batch_size: int = 512, max_length: int = 512,
                   context_words: int = 200, num_workers: int = 0, candidate_batch_size: int = 2048) -> list[list[float]]:
    """logit_scale * cosine for every candidate of every row, in the row's candidate order (the numbers evaluation.model_scores gives).

    Rows are encoded longest-context first in big batches under bf16 autocast, tokenized by `num_workers` DataLoader workers, and each
    batch's candidate scores are taken on the GPU right away, so no [rows, dim] matrix is kept."""
    texts = sorted({t for r in rows for t in r["candidates"]})
    position = {t: i for i, t in enumerate(texts)}
    embeddings = encode_texts(model, tokenizer, texts, device, batch_size=candidate_batch_size).to(device)
    order = sorted(range(len(rows)), key=lambda i: -(len(rows[i]["before"]) + len(rows[i]["after"])))  # similar lengths share a batch: less padding
    loader = DataLoader(order, batch_size=batch_size, shuffle=False, num_workers=num_workers,
                        collate_fn=_QueryBatches(tokenizer, rows, max_length, context_words), persistent_workers=False)
    out: list[Optional[list[float]]] = [None] * len(rows)
    done, report_every = 0, max(1, len(rows) // 20)
    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
        for indices, batch in loader:
            queries = model.encode_queries(**{k: v.to(device, non_blocking=True) for k, v in batch.items()})
            owner = torch.tensor([b for b, i in enumerate(indices) for _ in rows[i]["candidates"]], device=device)
            which = torch.tensor([position[t] for i in indices for t in rows[i]["candidates"]], device=device)
            flat = (logit_scale * (queries[owner].float() * embeddings[which]).sum(-1)).cpu().tolist()
            cursor = 0
            for i in indices:
                n = len(rows[i]["candidates"])
                out[i] = flat[cursor:cursor + n]
                cursor += n
            if done // report_every != (done + len(indices)) // report_every:
                print(f"scored {done + len(indices)}/{len(rows)} rows")
            done += len(indices)
    return out


def row_margin(row: dict, scores: list[float], prior_weight: float = 0.0) -> float:
    """Gold class score minus the best other candidate's score. Candidates of the gold's class (or, without units, its spellings) are not "other"."""
    combined = [s + prior_weight * prior(f) for s, f in zip(scores, row["freqs"])]
    if row.get("units"):
        gold = [i for i, u in enumerate(row["units"]) if u == row["target_unit"]]
    else:
        gold = [i for i, c in enumerate(row["candidates"]) if row["target"] is not None and same_expansion(c, row["target"])]
    if not gold:
        return float("-inf")
    others = [combined[i] for i in range(len(combined)) if i not in gold]
    best_gold = max(combined[i] for i in gold)
    return best_gold - max(others) if others else float("inf")


def sense_of(row: dict) -> tuple:
    return row.get("key"), row.get("target_unit") or row.get("target")


def choose_drops(rows: list[dict], margins: list[float], drop_fraction: float, margin: float, min_rows_per_sense: int,
                 keep_sources: Iterable[str] = (), seed: int = 0, sense_counts: Optional[Counter] = None) -> dict:
    """Pick which scored rows to leave out.

    `rows` and `margins` are the scored rows; `sense_counts` counts every training row per (key, sense class), scored or not (defaults to the
    scored rows). Easy rows not in `keep_sources` are shuffled with `seed` and taken in that order until `drop_fraction` of them are dropped,
    skipping a row whose (key, sense) would fall below `min_rows_per_sense`. Returns the dropped row indices and the counts behind them."""
    keep = set(keep_sources or ())
    counts = Counter(sense_counts) if sense_counts is not None else Counter(sense_of(r) for r in rows)
    easy = [i for i, m in enumerate(margins) if m >= margin]
    protected = [i for i in easy if rows[i].get("source") in keep]
    eligible = [i for i in easy if rows[i].get("source") not in keep]
    target = int(round(drop_fraction * len(eligible)))
    random.Random(seed).shuffle(eligible)
    dropped, floored = [], 0
    for i in eligible:
        if len(dropped) >= target:
            break
        sense = sense_of(rows[i])
        if counts[sense] - 1 < min_rows_per_sense:
            floored += 1
            continue
        counts[sense] -= 1
        dropped.append(i)
    touched = {sense_of(rows[i]) for i in dropped}
    return {"dropped": sorted(dropped), "easy": len(easy), "protected_easy": len(protected), "eligible_easy": len(eligible),
            "target_drop": target, "skipped_by_sense_floor": floored, "senses_touched": len(touched),
            "min_remaining_in_touched_sense": min((counts[s] for s in touched), default=None), "remaining_per_sense": counts}


def histogram(values: list[float], edges=MARGIN_EDGES) -> list[dict]:
    """Counts per margin bin: (-inf, e0), [e0, e1), ..., [e_last, inf)."""
    array = np.array([v for v in values if not np.isnan(v)], dtype=float)
    bounds = [-np.inf, *edges, np.inf]
    return [{"from": lo if np.isfinite(lo) else None, "to": hi if np.isfinite(hi) else None, "rows": int(((array >= lo) & (array < hi)).sum())}
            for lo, hi in zip(bounds[:-1], bounds[1:])]


def quantiles(values: list[float], points=(0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99)) -> dict:
    finite = np.array([v for v in values if np.isfinite(v)], dtype=float)
    return {str(q): float(np.quantile(finite, q)) for q in points} if len(finite) else {}


def breakdown(rows: list[dict], margins: list[float], dropped: set, margin: float, field) -> dict:
    """Per group: scored rows, correct, easy, dropped, and top-1."""
    groups: dict[str, Counter] = defaultdict(Counter)
    for i, (row, m) in enumerate(zip(rows, margins)):
        g = groups[str(field(row))]
        g["scored"] += 1
        g["correct"] += m > 0
        g["easy"] += m >= margin
        g["dropped"] += i in dropped
    return {name: {**dict(c), "top1": c["correct"] / c["scored"]} for name, c in sorted(groups.items())}


def read_train(path: str, names: dict, context_words: int, max_rows: Optional[int] = None) -> tuple[list[dict], dict]:
    """Every line of train.jsonl that training would read, prepared as load_split prepares it and tagged with its line number. Blank lines,
    lines without base_expansion (load_split skips them) and lines past `max_rows` are not returned, so they pass through untouched."""
    rows, skipped, lines = [], Counter(), 0
    with open(path, "rb") as handle:
        for number, line in enumerate(handle):
            lines = number + 1
            if not line.strip():
                skipped["blank"] += 1
                continue
            if max_rows and len(rows) >= max_rows:
                skipped["past_max_rows"] += 1
                continue
            raw = json.loads(line)
            if not raw.get("base_expansion"):
                skipped["no_base_expansion"] += 1
                continue
            row = prepare_row(raw, names["titles"], names["categories"], context_words)
            row[LINE_FIELD] = number
            rows.append(row)
    return rows, {"lines": lines, "rows_read": len(rows), **skipped}


def write_filtered(path: str, out_path: str, drop_lines: set) -> dict:
    """Copy `path` to `out_path` line by line, byte for byte, leaving out the lines numbered in `drop_lines`."""
    kept = dropped = 0
    with open(path, "rb") as source, open(out_path, "wb") as out:
        for number, line in enumerate(source):
            if number in drop_lines:
                dropped += 1
                continue
            out.write(line)
            kept += 1
    return {"lines_written": kept, "lines_dropped": dropped}


def filter_train(model, tokenizer, config: dict, train_path: str, names: dict, device: str, drop_fraction: float = 0.5, margin: float = 3.0,
                 min_rows_per_sense: int = 20, keep_sources: Iterable[str] = (), synthetic_sources: Iterable[str] = ("swapped", "geresh_swap"),
                 seed: int = 0, context_words: Optional[int] = None, max_length: Optional[int] = None, candidate_source: str = "dataset",
                 min_candidates: int = 2, prior_weight: float = 0.0, batch_size: int = 512, num_workers: int = 0,
                 max_rows: Optional[int] = None, lexicon=None) -> dict:
    """Score the rows of `train_path` that training keeps, choose the drops, and return {"drop_lines", "report", "records"}:
    the line numbers to leave out of train.jsonl, the report, and one record per scored row (line, id, source, kind, key, margin, dropped)."""
    from .evaluation import model_scores

    context_words = context_words or int(config.get("context_words", 200))
    max_length = max_length or int(config.get("max_length", 512))
    logit_scale = float(config.get("logit_scale", 1.0))
    started = time.monotonic()
    rows, read_report = read_train(train_path, names, context_words, max_rows)
    attached, attach_report = attach_candidates(rows, lexicon, min_candidates, training=True, candidate_source=candidate_source)
    del rows
    scored = [r for r in attached if len(r["candidates"]) >= 2]
    print(f"read {read_report} and attached {attach_report} in {time.monotonic() - started:.0f}s; scoring {len(scored)} rows")

    started = time.monotonic()
    if config.get("architecture", "siamese") == "siamese":
        scores = siamese_scores(model, tokenizer, scored, device, logit_scale, batch_size=batch_size, max_length=max_length,
                                context_words=context_words, num_workers=num_workers)
    else:
        scores = model_scores(model, tokenizer, scored, device, logit_scale, max_length=max_length, context_words=context_words)
    score_seconds = time.monotonic() - started
    print(f"scored {len(scored)} rows in {score_seconds:.0f}s ({len(scored) / max(score_seconds, 1e-9):.0f} rows/s)")

    margins = [row_margin(r, s, prior_weight) for r, s in zip(scored, scores)]
    sense_counts = Counter(sense_of(r) for r in attached)
    choice = choose_drops(scored, margins, drop_fraction, margin, min_rows_per_sense, keep_sources, seed, sense_counts)
    dropped = set(choice.pop("dropped"))
    remaining = choice.pop("remaining_per_sense")
    synthetic = set(synthetic_sources)
    correct_margins = [m for m in margins if m > 0]
    report = {
        "context_words": context_words, "max_length": max_length, "logit_scale": logit_scale, "architecture": config.get("architecture", "siamese"),
        "model_config": config, "read": read_report, "candidates": attach_report,
        "rows_scored": len(scored), "rows_passed_through_single_candidate": len(attached) - len(scored),
        "scored_with_added_gold_candidate": sum(str(r.get("target_unit") or "").startswith("gold:") for r in scored),
        "score_seconds": round(score_seconds, 1), "rows_per_second": round(len(scored) / max(score_seconds, 1e-9), 1),
        "top1": sum(m > 0 for m in margins) / max(len(margins), 1), "correct": len(correct_margins),
        **choice, "dropped": len(dropped),
        "min_rows_per_sense_respected": all(remaining[sense_of(scored[i])] >= min_rows_per_sense for i in dropped),
        "senses": len(sense_counts), "senses_below_floor_before": sum(c < min_rows_per_sense for c in sense_counts.values()),
        "easy_at_margin": {str(m): sum(x >= m for x in margins) for m in ALTERNATIVE_MARGINS},
        "margin_histogram": histogram(margins),
        "margin_quantiles_correct_rows": quantiles(correct_margins),
        "margin_quantiles_all_rows": quantiles(margins),
        "by_source": breakdown(scored, margins, dropped, margin, lambda r: r.get("source") or "unknown"),
        "by_kind": breakdown(scored, margins, dropped, margin, lambda r: r.get("kind") or "abbreviation"),
        "synthetic_vs_real": breakdown(scored, margins, dropped, margin, lambda r: "synthetic" if r.get("source") in synthetic else "real"),
        "source_counts_all_training_rows": dict(Counter(r.get("source") or "unknown" for r in attached).most_common()),
    }
    records = [{"line": r[LINE_FIELD], "id": r.get("id"), "source": r.get("source"), "kind": r.get("kind"), "key": r.get("key"),
                "target_unit": r.get("target_unit"), "candidates": len(r["candidates"]), "margin": round(m, 4), "dropped": i in dropped}
               for i, (r, m) in enumerate(zip(scored, margins))]
    return {"drop_lines": sorted(scored[i][LINE_FIELD] for i in dropped), "report": report, "records": records}
