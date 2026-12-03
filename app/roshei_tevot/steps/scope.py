"""Run the released BeRTevot over exported text sections (scope run): detect every abbreviation-like token, score it in its section's context, and keep its
query vector. Output records match translation-engine's experiments/book_prior/gm_rt.py, so the gap-mining tools read them, plus not_abbreviation_p,
the token's segment and the row of its query vector.

A section row (export_scope.py in translation-engine): {sid, index_title, family, vtitle, ref, segment_refs, segments}.
A section's text is its segments joined with newlines (`RosheiTevot.find` cleans line by line, so a token's segment is the line it is on).
"""
import bisect
import contextlib
import time
from typing import Iterable, Optional

import numpy as np

TOP_SENSES = 5
TOP_READINGS = 4
CONTEXT_WORDS = 200          # the release's predict.CONTEXT_WORDS: encode_query keeps this many words either side


def context_words(text: str, start: int, end: int, n: int = CONTEXT_WORDS) -> tuple[str, str]:
    """The `before` / `after` the release would build from text[:start] / text[end:], cut to the n words encode_query keeps (it joins the last / first n
    words of `.split()` with spaces, so passing exactly those is the same query). Without the cut every token of a long section re-splits the whole section."""
    before, width = "", 2000
    while True:
        lo = max(0, start - width)
        words = text[lo:start].split()
        if lo > 0 and text[lo - 1].strip() and words and not text[lo].isspace():
            words = words[1:]                       # the first word may be cut
        if lo == 0 or len(words) >= n:
            before = " ".join(words[-n:])
            break
        width *= 2
    width = 2000
    while True:
        hi = min(len(text), end + width)
        words = text[end:hi].split()
        if hi < len(text) and words and not text[hi].isspace() and not text[hi - 1].isspace():
            words = words[:-1]
        if hi == len(text) or len(words) >= n:
            return before, " ".join(words[:n])
        width *= 2


def speed_up(pkg) -> None:
    """Memoize the release's pure string helpers that dominate CPU time once the encoder is on a GPU (book_tables.same_reading, vendor.detect.parses,
    which the book tables call for every reading pair). Results are unchanged."""
    import functools

    if getattr(pkg, "_scope_speedups", False):
        return
    same = functools.lru_cache(maxsize=4_000_000)(pkg.book_tables.same_reading)
    pkg.book_tables.same_reading = same
    raw = pkg.vendor.detect.parses
    cached = functools.lru_cache(maxsize=1_000_000)(lambda s: tuple(raw(s)))

    def parses(surface):
        return list(cached(surface))
    for module in (pkg.book_tables, pkg.predict, pkg.index, pkg.vendor.detect):
        if getattr(module, "parses", None) is raw:
            module.parses = parses
    pkg._scope_speedups = True


def set_precision(precision: str) -> None:
    """fp16: autocast in `precision_context`; tf32: fp32 weights with TF32 matmuls; fp32: TF32 off."""
    import torch

    tf32 = precision in ("tf32", "fp16")
    torch.backends.cuda.matmul.allow_tf32 = tf32
    torch.backends.cudnn.allow_tf32 = tf32


def precision_context(precision: str, device: str):
    import torch

    if precision == "fp16" and device.startswith("cuda"):
        return torch.autocast("cuda", dtype=torch.float16)
    return contextlib.nullcontext()


def token_record(t: dict, res: dict) -> dict:
    out = {"surface": t["surface"], "start": t["start"], "end": t["end"], "n_readings": res.get("n_readings", 0), "top_cosine": res.get("top_cosine"),
           "not_abbreviation_p": res.get("not_abbreviation_p"),
           "senses": [{"text": s["text"], "p": round(s["probability"], 4), "label": s.get("label", ""), "readings": [r["text"] for r in s["readings"][:TOP_READINGS]]}
                      for s in res.get("senses", [])[:TOP_SENSES]]}
    if out["top_cosine"] is not None:
        out["top_cosine"] = round(out["top_cosine"], 4)
    return out


class ShardScorer:
    """Scores sections in chunks of about `chunk_tokens` tokens: one `RosheiTevot.score` call per chunk, so contexts are batched across sections."""

    def __init__(self, rt, precision: str = "fp16", chunk_tokens: int = 2048, device: str = "cuda"):
        self.rt, self.precision, self.chunk_tokens, self.device = rt, precision, chunk_tokens, device

    def _prepare(self, section: dict) -> tuple[dict, list[dict], list[dict]]:
        text = "\n".join(section["segments"])
        cleaned, tokens = self.rt.find(text)
        title = section["index_title"]
        book = title if self.rt.book_tables.knows(title) else None
        line_starts = [0] + [i + 1 for i, ch in enumerate(cleaned) if ch == "\n"]
        rows = []
        for t in tokens:
            t["seg"] = bisect.bisect_right(line_starts, t["start"]) - 1
            before, after = context_words(cleaned, t["start"], t["end"])
            rows.append({"surface": t["surface"], "before": before, "after": after, "book": book})
        head = {"sid": section["sid"], "index_title": title, "family": section.get("family"), "ref": section.get("ref"), "book_table": book is not None,
                "segment_refs": section.get("segment_refs"), "text": cleaned}
        return head, tokens, rows

    def _score(self, rows: list[dict]) -> tuple[list[dict], np.ndarray]:
        import torch

        self.rt._query_cache.clear()          # every row of the chunk stays cached through score(), so its query vectors are read back without encoding again
        with precision_context(self.precision, self.device), torch.inference_mode():
            results = self.rt.score(rows)
            vectors = self.rt._encode_queries(rows)
        self.rt._query_cache.clear()
        return results, vectors.to(torch.float16).numpy()

    def run(self, sections: Iterable[dict], log_every: int = 20000) -> tuple[list[dict], np.ndarray, dict]:
        """(section records with tokens, query vectors [n_tokens, hidden] float16 in record order, stats)."""
        records, vecs = [], []
        pending: list[tuple[dict, list[dict], list[dict]]] = []
        n_pending = 0
        stats = {"sections": 0, "sections_with_tokens": 0, "words": 0, "tokens": 0, "no_candidates": 0, "encode_seconds": 0.0}
        t0 = time.time()
        next_log = log_every

        def flush():
            nonlocal pending, n_pending, next_log
            if not pending:
                return
            rows = [r for _, _, rs in pending for r in rs]
            t1 = time.time()
            results, vectors = self._score(rows)
            stats["encode_seconds"] += time.time() - t1
            k = 0
            for head, tokens, _ in pending:
                out = []
                for t in tokens:
                    rec = token_record(t, results[k])
                    rec["seg"] = t["seg"]
                    rec["q"] = stats["tokens"] + k
                    out.append(rec)
                    stats["no_candidates"] += int(results[k].get("n_readings", 0) == 0)
                    k += 1
                records.append({**head, "tokens": out})
            vecs.append(vectors)
            stats["tokens"] += len(rows)
            pending, n_pending = [], 0
            if stats["tokens"] >= next_log:
                el = time.time() - t0
                print(f"  {stats['tokens']} tokens, {stats['sections']} sections, {stats['tokens'] / el:.0f} tokens/s", flush=True)
                next_log += log_every

        for section in sections:
            stats["sections"] += 1
            stats["words"] += sum(len(s.split()) for s in section["segments"])
            head, tokens, rows = self._prepare(section)
            if not tokens:
                continue
            stats["sections_with_tokens"] += 1
            pending.append((head, tokens, rows))
            n_pending += len(rows)
            if n_pending >= self.chunk_tokens:
                flush()
        flush()
        stats["seconds"] = round(time.time() - t0, 1)
        stats["encode_seconds"] = round(stats["encode_seconds"], 1)
        stats["tokens_per_second"] = round(stats["tokens"] / max(stats["seconds"], 1e-9), 1)
        hidden = vecs[0].shape[1] if vecs else 768
        return records, (np.concatenate(vecs) if vecs else np.zeros((0, hidden), np.float16)), stats


def compare(a: list[dict], b: list[dict]) -> dict:
    """Parity between two runs over the same sections: top-1 sense agreement (tokens with candidates) and |delta not_abbreviation_p|."""
    by_sid = {r["sid"]: r for r in b}
    n = agree = n_head = 0
    deltas = []
    worst: list[tuple[float, str, str]] = []
    for r in a:
        other = by_sid.get(r["sid"])
        if other is None:
            continue
        for x, y in zip(r["tokens"], other["tokens"]):
            if x["senses"] and y["senses"]:
                n += 1
                agree += int(x["senses"][0]["text"] == y["senses"][0]["text"])
            if x.get("not_abbreviation_p") is not None and y.get("not_abbreviation_p") is not None:
                n_head += 1
                d = abs(x["not_abbreviation_p"] - y["not_abbreviation_p"])
                deltas.append(d)
                worst.append((d, r["sid"], x["surface"]))
    deltas_arr = np.array(deltas) if deltas else np.zeros(1)
    worst.sort(reverse=True)
    return {"tokens_with_senses": n, "top1_agreement": agree / n if n else None, "head_tokens": n_head, "max_delta_nap": float(deltas_arr.max()),
            "mean_delta_nap": float(deltas_arr.mean()), "share_delta_nap_ge_0.01": float((deltas_arr >= 0.01).mean()), "worst": worst[:10]}


def passes(report: dict, min_agreement: float = 0.999, max_delta: float = 0.01) -> bool:
    return bool(report["top1_agreement"] is not None and report["top1_agreement"] >= min_agreement and report["max_delta_nap"] < max_delta)


def read_jsonl_gz(path: str) -> list[dict]:
    import gzip
    import json

    with gzip.open(path, "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl_gz(path: str, rows: list[dict]) -> None:
    import gzip
    import json

    with gzip.open(path, "wt", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def maybe_limit(sections: list[dict], max_sections: Optional[int]) -> list[dict]:
    return sections[:max_sections] if max_sections else sections
