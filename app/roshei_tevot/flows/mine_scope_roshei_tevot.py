import collections
import gzip
import json
import shutil
import tempfile
import time
from pathlib import Path
from typing import Optional

import numpy as np

from roshei_tevot.steps.mining import Tokens, cluster_surface, select_pool, signals
from roshei_tevot.steps.release import load_release
from roshei_tevot.steps.scope import speed_up
from utils.gcs import blob_exists, download_blob_to_path, list_blob_names, read_blob_text, upload_blob
from utils.slack import notify_workflow_event, slack_notified_flow


WORKFLOW_NAME = "mine-scope-roshei-tevot"
REVISION = "a268ffedb3d6f353ed15f82e448667bfe99b77c1"     # d7ad37456e plus a letter_play tag; same weights and index
REFERENCE = ['ז"ל', 'רש"י', 'ע"ש', "וכו'", 'א"כ', 'אע"פ', 'ר"ל', 'כ"כ', 'ג"כ', 'מ"מ', 'ע"כ', 'הקב"ה', "וגו'", 'ב"ה', 'א"ר', 'ז"א', 'כ"ש', 'ע"ז', 'ד"ה', 'ת"ח']
WINDOW, SNIP = 600, 60


def snippet(text: str, s: int, e: int, w: int) -> str:
    return text[max(0, s - w):s] + "⟦" + text[s:e] + "⟧" + text[e:e + w]


@slack_notified_flow(workflow_name=WORKFLOW_NAME, log_prints=True)
def mine_scope_roshei_tevot_flow(
    run_name: str = "scope-20261203",
    bucket: str = "sefaria-ml-models",
    runs_prefix: str = "roshei-tevot/scope-runs",
    revision: str = REVISION,
    min_count: int = 30,
    max_k: int = 6,
    min_cluster: int = 5,
    min_silhouette: float = 0.15,
    ref_percentile: float = 99.0,
    max_nap09_share: float = 0.5,
    pool_size: int = 5000,
    pool_oversample: float = 1.25,
    per_group: int = 2,
    exclusions_blob: Optional[str] = None,
    max_shards: Optional[int] = None,
    cache_root: str = "/tmp/hf-cache",
    output_name: str = "mining",
) -> dict:
    """(3) Per surface with >= min_count tokens, spherical k-means of its query vectors (k by silhouette, see steps/mining.py); each cluster's centroid
    against the surface's readings (the release's candidates plus every reading the run showed for it); clusters far from every reading (below the
    ref_percentile-th percentile of the reference surfaces' clusters, which the lexicon covers) and not mostly not_abbreviation_p >= 0.9 are flagged as
    likely missing readings, ranked by size x (1 - cosine).
    (4) A labelling pool: uncertain tokens (margin < 0.2, top_cosine < 0.5, no candidates, not_abbreviation_p 0.3-0.9; numerals read as numbers left out)
    spread over families, surface-clusters (at most per_group each) and works. exclusions_blob ({cids, context_keys, side}) drops labelled tokens; without it
    the pool is oversampled by pool_oversample and every case carries its pick round so it can be trimmed after filtering.
    Writes to gs://<bucket>/<runs_prefix>/<run_name>/<output_name>/ (default mining/)."""
    import torch

    t0 = time.time()
    run = f"{runs_prefix}/{run_name}"
    out = f"{run}/{output_name}"
    work = Path(tempfile.mkdtemp(dir="/tmp", prefix="rt-mine-"))
    try:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        rt, pkg, _ = load_release(device=device, revision=revision, cache_dir=cache_root)
        speed_up(pkg)
        hebrew = pkg.vendor.hebrew
        shards = sorted({n.split("/")[-2] for n in list_blob_names(bucket, f"{run}/shards/") if n.endswith("/_SUCCESS")})
        if max_shards:
            shards = shards[:max_shards]
        T, Qs = Tokens(), []
        for k, name in enumerate(shards):
            tok, qv = str(work / f"{name}.tokens.jsonl.gz"), str(work / f"{name}.qvecs.npy")
            download_blob_to_path(bucket, f"{run}/shards/{name}/tokens.jsonl.gz", tok)
            download_blob_to_path(bucket, f"{run}/shards/{name}/qvecs.npy", qv)
            Qs.append(torch.from_numpy(T.add_shard(name, tok, qv, hebrew.numeral_value, hebrew.clean)).to(device))
            Path(qv).unlink()
            if k % 20 == 0:
                print(f"loaded {k + 1}/{len(shards)} shards, {len(T)} tokens, {round(time.time() - t0)}s")
        Q = torch.cat(Qs)
        del Qs
        print(f"{len(T)} tokens, query vectors {tuple(Q.shape)} on {torch.cuda.get_device_name(0) if device == 'cuda' else 'cpu'}, {round(time.time() - t0)}s")

        # ---- (3) clusters ---------------------------------------------------------------------------------------------------------
        by_surface = collections.defaultdict(list)
        for i, s in enumerate(T.surface):
            by_surface[s].append(i)
        frequent = sorted((s for s, v in by_surface.items() if len(v) >= min_count), key=lambda s: -len(by_surface[s]))
        # a reading's typical top_cosine where the model is sure of it (not_abbreviation_p < 0.5, top-2 margin >= 0.5): cosines run on different scales per
        # reading (a name such as רבי שלמה יצחקי sits near 0.55-0.65 in correct contexts, אם כן near 0.8), so a cluster is judged against its own reading
        sure = collections.defaultdict(list)
        for i in range(len(T)):
            if T.top[i] is not None and T.top_cos[i] is not None and (T.nap[i] is None or T.nap[i] < 0.5) and (T.margin[i] is None or T.margin[i] >= 0.5):
                sure[T.top[i]].append(T.top_cos[i])
        typical = {r: float(np.median(v)) for r, v in sure.items() if len(v) >= 5}
        cluster_of = np.full(len(T), -1, dtype=np.int32)
        clusters = []
        t1 = time.time()
        for n_done, s in enumerate(frequent):
            idx = by_surface[s]
            X = torch.nn.functional.normalize(Q[idx].float(), dim=1)
            labels, C, k, sil = cluster_surface(X, max_k, min_cluster, min_silhouette)
            texts = list(dict.fromkeys(list(rt.candidates(s)) + sorted(T.readings.get(s, ()))))
            E = rt._expansion_vectors(texts).to(X.device).float() if texts else None
            cos = (C @ E.T) if E is not None else None
            lab = labels.cpu().numpy()
            for c in range(k):
                members = [idx[j] for j in np.where(lab == c)[0]]
                if not members:
                    continue
                Xi = X[torch.as_tensor(np.where(lab == c)[0], device=X.device)]
                near = (Xi @ C[c]).argsort(descending=True)[:5].cpu().numpy()
                tops = collections.Counter(T.top[i] for i in members)
                naps = [T.nap[i] for i in members if T.nap[i] is not None]
                tcs = [T.top_cos[i] for i in members if T.top_cos[i] is not None]
                rec = {"gid": len(clusters), "surface": s, "cluster": c, "k": k, "silhouette": None if sil is None else round(sil, 4), "surface_count": len(idx), "size": len(members),
                       "works": len({T.title[i] for i in members}), "families": len({T.family[i] for i in members}),
                       "top_works": collections.Counter(T.title[i] for i in members).most_common(3),
                       "n_readings": len(texts), "nearest_reading": None, "nearest_cos": None,
                       "top_reading_share": {(t if t is not None else "(none)"): round(n / len(members), 3) for t, n in tops.most_common(6)},
                       "mean_nap": round(float(np.mean(naps)), 4) if naps else None, "share_nap_ge_0.9": round(float(np.mean([p >= 0.9 for p in naps])), 3) if naps else None,
                       "mean_top_cosine": round(float(np.mean(tcs)), 4) if tcs else None,
                       "share_numeral": round(float(np.mean([T.numeral[i] for i in members])), 3),
                       "majority_top": tops.most_common(1)[0][0],
                       "examples": [{"shard": T.shards[T.shard[members[j]]], "sid": T.sid[members[j]], "start": T.start[members[j]], "_i": members[j]} for j in near]}
                if cos is not None:
                    j = int(cos[c].argmax())
                    rec["nearest_reading"], rec["nearest_cos"] = texts[j], round(float(cos[c, j]), 4)
                    rec["top3_readings_by_cos"] = [(texts[int(x)], round(float(cos[c, int(x)]), 4)) for x in cos[c].argsort(descending=True)[:3]]
                cluster_of[members] = len(clusters)
                clusters.append(rec)
            if n_done % 500 == 0:
                print(f"clustered {n_done + 1}/{len(frequent)} surfaces, {len(clusters)} clusters, {round(time.time() - t1)}s")
        del Q
        if device == "cuda":
            torch.cuda.empty_cache()

        # distance: how far the cluster's tokens sit below what their chosen reading normally gets (typical top_cosine of that reading minus the cluster's
        # mean top_cosine); a cluster with no candidates at all has distance 1. Threshold: the ref_percentile-th percentile (over clusters) of that gap over
        # the clusters of reference surfaces, whose lexicon is complete, so ~(100 - ref_percentile)% of their tokens would be flagged by mistake.
        for c in clusters:
            r = c["majority_top"]
            c["typical_cos_of_reading"] = round(typical[r], 4) if r in typical else None
            if r is None or c["mean_top_cosine"] is None:
                c["gap"] = 1.0
            elif r in typical:
                c["gap"] = round(typical[r] - c["mean_top_cosine"], 4)
            else:
                c["gap"] = None
        # per cluster, not per token: weighting by size let the reference surfaces' big, tight clusters pull the cut down to 0.058 on scope-20261203,
        # which flagged a quarter of all clusters
        ref = [c["gap"] for c in clusters if c["surface"] in REFERENCE and c["gap"] is not None]
        everything = np.array([c["gap"] for c in clusters if c["gap"] is not None])
        thr = float(np.percentile(ref, ref_percentile)) if ref else float(np.percentile(everything, 90))
        for c in clusters:
            far = c["gap"] is not None and c["gap"] > thr
            c["likely_missing_reading"] = bool(far and (c["share_nap_ge_0.9"] is None or c["share_nap_ge_0.9"] < max_nap09_share) and c["share_numeral"] < 0.5)
            c["score"] = round(c["size"] * (c["gap"] if c["gap"] is not None else 0.0), 2)
        flagged = sorted([c for c in clusters if c["likely_missing_reading"]], key=lambda c: -c["score"])

        # ---- (4) pool -------------------------------------------------------------------------------------------------------------
        excl_cids, excl_keys, side = set(), set(), 30
        if exclusions_blob and blob_exists(bucket, exclusions_blob):
            ex = json.loads(read_blob_text(bucket, exclusions_blob))
            excl_cids, excl_keys, side = set(ex["cids"]), {tuple(k) for k in ex["context_keys"]}, ex.get("side", 30)
        eligible = []
        sig_count = collections.Counter()
        for i in range(len(T)):
            sg = signals(T, i)
            if sg and f"{T.sid[i]}:{T.start[i]}" not in excl_cids:
                eligible.append(i)
                for x in sg:
                    sig_count[x] += 1
        n_pick = pool_size if excl_cids else int(pool_size * pool_oversample)
        group_of = (lambda i: (T.surface[i], int(cluster_of[i])))
        picked = select_pool(T, group_of, eligible, n_pick, per_group=per_group)
        rank = {i: r for r, i in enumerate(picked)}
        round_of = {}
        seen_g = collections.Counter()
        for i in picked:
            round_of[i] = seen_g[group_of(i)]
            seen_g[group_of(i)] += 1
        print(f"pool: {len(eligible)} eligible, {len(picked)} picked, {round(time.time() - t0)}s")

        # ---- pass 2: contexts -----------------------------------------------------------------------------------------------------
        need = collections.defaultdict(dict)                       # shard index -> (sid, start) -> row
        for c in flagged + [c for c in clusters if c["surface"] in REFERENCE]:
            for e in c["examples"]:
                need[T.shard[e["_i"]]][(T.sid[e["_i"]], T.start[e["_i"]])] = e["_i"]
        for i in picked:
            need[T.shard[i]][(T.sid[i], T.start[i])] = i
        text_of = {}
        cases = []
        bare_of = pkg.vendor.detect.parses
        norm = lambda x: " ".join(x.split())                        # noqa: E731
        dropped_key = 0
        for si, want in need.items():
            name = T.shards[si]
            with gzip.open(work / f"{name}.tokens.jsonl.gz", "rt", encoding="utf-8") as f:
                for line in f:
                    r = json.loads(line)
                    for t in r["tokens"]:
                        i = want.get((r["sid"], t["start"]))
                        if i is None:
                            continue
                        s, e, text = t["start"], t["end"], r["text"]
                        text_of[i] = snippet(text, s, e, SNIP)
                        if i in rank:
                            key = (r["index_title"], norm(text[max(0, s - side):s]) + "|" + t["surface"] + "|" + norm(text[e:e + side]))
                            if key in excl_keys:
                                dropped_key += 1
                                continue
                            senses = t["senses"]
                            cases.append({"cid": f"{r['sid']}:{s}", "pid": r["sid"], "shard": name, "q": t["q"], "index_title": r["index_title"], "family": r["family"],
                                          "book_table": r["book_table"], "ref": (r.get("segment_refs") or [r.get("ref")])[min(t.get("seg", 0), len(r.get("segment_refs") or [1]) - 1)],
                                          "surface": t["surface"], "bare": min([b for _p, b in bare_of(t["surface"])] + [t["surface"]], key=len), "start": s, "end": e,
                                          "nocand": not senses, "top_cosine": t.get("top_cosine"), "not_abbreviation_p": t.get("not_abbreviation_p"),
                                          "flags": signals(T, i), "control": False, "margin": T.margin[i], "rt_top": [x["text"] for x in senses[:3]],
                                          "cluster": int(cluster_of[i]), "surface_cluster": f"{t['surface']}#{int(cluster_of[i])}", "pick_rank": rank[i], "pick_round": round_of[i],
                                          "source": "pool_20261204", "context": snippet(text, s, e, WINDOW), "near": text[max(0, s - 90):s] + " " + text[e:e + 90]})
        cases.sort(key=lambda c: c["pick_rank"])
        for c in clusters:
            for e in c["examples"]:
                e["context"] = text_of.get(e.pop("_i"))

        # ---- write ----------------------------------------------------------------------------------------------------------------
        local = work / "mining"
        (local / "pool").mkdir(parents=True)
        with gzip.open(local / "clusters.jsonl.gz", "wt", encoding="utf-8") as f:
            for c in clusters:
                f.write(json.dumps(c, ensure_ascii=False) + "\n")
        with open(local / "likely_missing.jsonl", "w", encoding="utf-8") as f:
            for c in flagged:
                f.write(json.dumps(c, ensure_ascii=False) + "\n")
        with open(local / "pool" / "cases.jsonl", "w", encoding="utf-8") as f:
            for c in cases:
                f.write(json.dumps(c, ensure_ascii=False) + "\n")
        ks = collections.Counter(c["k"] for c in clusters if c["cluster"] == 0)
        summary = {"run": run_name, "release_revision": revision, "tokens": len(T), "surfaces": len(by_surface), "surfaces_clustered": len(frequent),
                   "tokens_in_clustered_surfaces": int((cluster_of >= 0).sum()), "clusters": len(clusters), "k_distribution": dict(sorted(ks.items())),
                   "method": f"spherical k-means k=1..{max_k}, k>1 kept when silhouette >= {min_silhouette} and every cluster >= {min_cluster}",
                   "threshold": {"gap_above": round(thr, 4), "rule": f"{ref_percentile}th percentile (over clusters) of the reference surfaces' cluster gaps (typical top_cosine of the chosen reading minus the cluster's mean top_cosine); also share_nap_ge_0.9 < {max_nap09_share} and share_numeral < 0.5",
                                 "reference_surfaces": REFERENCE, "reference_clusters": len(ref),
                                 "reference_gap_percentiles": {p: round(float(np.percentile(ref, p)), 4) for p in (50, 75, 90, 95, 99, 100)} if ref else None,
                                 "all_clusters_gap_percentiles": {p: round(float(np.percentile(everything, p)), 4) for p in (25, 50, 75, 90, 95, 99)},
                                 "share_clusters_above": round(float((everything > thr).mean()), 4),
                                 "nearest_cos_percentiles_all": {p: round(float(np.percentile([c["nearest_cos"] for c in clusters if c["nearest_cos"] is not None], p)), 4) for p in (5, 25, 50)}},
                   "likely_missing": {"clusters": len(flagged), "tokens": sum(c["size"] for c in flagged), "surfaces": len({c["surface"] for c in flagged})},
                   "reference_clusters": [{k: c[k] for k in ("surface", "cluster", "size", "majority_top", "nearest_reading", "nearest_cos", "mean_top_cosine", "gap", "share_nap_ge_0.9")}
                                          for c in clusters if c["surface"] in REFERENCE],
                   "pool": {"eligible": len(eligible), "eligible_by_signal": dict(sig_count), "picked": len(picked), "cases": len(cases),
                            "dropped_by_context_key": dropped_key, "exclusions_applied": bool(excl_cids), "target": pool_size,
                            "by_signal": dict(collections.Counter(x for c in cases for x in c["flags"])),
                            "by_round": dict(collections.Counter(c["pick_round"] for c in cases)),
                            "families": len({c["family"] for c in cases}), "works": len({c["index_title"] for c in cases}),
                            "surface_clusters": len({c["surface_cluster"] for c in cases}), "surfaces": len({c["surface"] for c in cases}),
                            "in_clustered_surfaces": sum(c["cluster"] >= 0 for c in cases), "in_likely_missing_clusters": sum(c["cluster"] >= 0 and clusters[c["cluster"]]["likely_missing_reading"] for c in cases),
                            "by_family": dict(collections.Counter(c["family"] for c in cases).most_common()),
                            "top_works": collections.Counter(c["index_title"] for c in cases).most_common(15)},
                   "wall_seconds": round(time.time() - t0, 1)}
        (local / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1))
        for p in sorted(local.rglob("*")):
            if p.is_file():
                upload_blob(str(p), bucket, f"{out}/{p.relative_to(local)}")
        print(json.dumps({k: v for k, v in summary.items() if k not in ("reference_clusters",)}, ensure_ascii=False)[:3000])
        notify_workflow_event(workflow_name=WORKFLOW_NAME, title=f"{WORKFLOW_NAME} completed", status="completed",
                              details={"output": f"gs://{bucket}/{out}", "clusters": len(clusters), "likely_missing": len(flagged), "pool": len(cases),
                                       "wall_seconds": summary["wall_seconds"]})
        return summary
    finally:
        shutil.rmtree(work, ignore_errors=True)
