"""Mining a scope run (score-scope-roshei-tevot output): per-surface clusters of query vectors that no current reading explains (missing readings),
and a labelling pool that is uncertain and spread over clusters and works.

Clustering: spherical k-means on the GPU for each surface (as written) with >= min_count tokens, k = 1..max_k. k > 1 is kept only when its silhouette
(cosine, on a sample) is >= min_silhouette and every cluster has >= min_cluster tokens; among those the best silhouette wins. Why: k-means on unit vectors
is cheap enough to run for thousands of surfaces on one GPU, silhouette is a standard scale-free criterion, and the floor keeps a surface whose tokens
form one cloud (most of them) as one cluster instead of splitting it arbitrarily.
"""
import collections
import gzip
import json
import random
from typing import Optional

import numpy as np

WEIGHT = {"nap": 2.0, "nocand": 1.5, "margin": 1.0, "weak": 0.5}


# ---- loading --------------------------------------------------------------------------------------------------------------------

class Tokens:
    """Compact columns over every token of a run (one row per token, global row = shard offset + q) and the query vectors as one float16 array."""

    def __init__(self):
        self.surface, self.shard, self.sid, self.start, self.title, self.family = [], [], [], [], [], []
        self.top, self.nap, self.top_cos, self.margin, self.nocand, self.numeral, self.seg = [], [], [], [], [], [], []
        self.readings: dict[str, set] = collections.defaultdict(set)      # surface -> every reading the run showed for it
        self.shards: list[str] = []
        self.offsets: list[int] = []

    def add_shard(self, name: str, records_path: str, qvecs_path: str, numeral_value, clean) -> np.ndarray:
        si = len(self.shards)
        self.shards.append(name)
        self.offsets.append(len(self.surface))
        q = np.load(qvecs_path)
        n_before = len(self.surface)
        with gzip.open(records_path, "rt", encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                for t in r["tokens"]:
                    assert t["q"] == len(self.surface) - n_before, "tokens must be in query-vector order"
                    senses = t.get("senses") or []
                    self.surface.append(t["surface"]); self.shard.append(si); self.sid.append(r["sid"]); self.start.append(t["start"])
                    self.title.append(r["index_title"]); self.family.append(r.get("family") or r["index_title"]); self.seg.append(t.get("seg", 0))
                    self.top.append(senses[0]["text"] if senses else None)
                    self.nap.append(t.get("not_abbreviation_p"))
                    self.top_cos.append(t.get("top_cosine"))
                    self.margin.append(senses[0]["p"] - senses[1]["p"] if len(senses) >= 2 else None)
                    self.nocand.append(not senses)
                    nv = numeral_value(clean(t["surface"])) is not None
                    self.numeral.append(nv and (not senses or senses[0]["label"].startswith("the number")))
                    for s in senses:
                        self.readings[t["surface"]].update(s.get("readings") or [s["text"]])
        assert len(self.surface) - n_before == len(q), (name, len(q))
        return q

    def __len__(self):
        return len(self.surface)


# ---- clustering -----------------------------------------------------------------------------------------------------------------

def spherical_kmeans(X, k: int, iters: int = 30, seed: int = 0):
    """X: (n, d) unit rows on the GPU. Returns (labels, unit centroids). k-means++ start."""
    import torch

    g = torch.Generator(device=X.device).manual_seed(seed)
    n = X.shape[0]
    first = torch.randint(n, (1,), generator=g, device=X.device)
    C = X[first]
    for _ in range(1, k):
        d = (1 - (X @ C.T).max(1).values).clamp(min=0)
        p = d / d.sum() if d.sum() > 0 else torch.full_like(d, 1.0 / n)
        C = torch.cat([C, X[torch.multinomial(p, 1, generator=g)]])
    labels = None
    for _ in range(iters):
        new = (X @ C.T).argmax(1)
        if labels is not None and torch.equal(new, labels):
            break
        labels = new
        sums = torch.zeros_like(C).index_add_(0, labels, X)
        counts = torch.bincount(labels, minlength=k)
        empty = counts == 0
        sums[empty] = C[empty]
        C = torch.nn.functional.normalize(sums, dim=1)
    return labels, C


def silhouette(X, labels, k: int) -> float:
    """Cosine silhouette (distance 1 - cos) over the rows given (a sample)."""
    import torch

    D = 1 - X @ X.T
    onehot = torch.nn.functional.one_hot(labels, k).float()
    counts = onehot.sum(0)
    mean_to = (D @ onehot) / counts.clamp(min=1)          # (n, k): mean distance to each cluster (own cluster includes self, fixed below)
    own = labels
    n_own = counts[own]
    a = mean_to[torch.arange(len(labels)), own] * n_own / (n_own - 1).clamp(min=1)
    other = mean_to.clone()
    other[torch.arange(len(labels)), own] = float("inf")
    other[:, counts == 0] = float("inf")
    b = other.min(1).values
    s = (b - a) / torch.maximum(a, b).clamp(min=1e-9)
    s[n_own <= 1] = 0
    return float(s.mean())


def cluster_surface(Xall, max_k: int, min_cluster: int, min_silhouette: float, fit_sample: int = 20000, sil_sample: int = 2000, seed: int = 0):
    """(labels for every row, unit centroids, chosen k, silhouette of the chosen k or None)."""
    import torch

    n = Xall.shape[0]
    gen = torch.Generator(device="cpu").manual_seed(seed)
    fit_idx = torch.randperm(n, generator=gen)[:fit_sample].to(Xall.device) if n > fit_sample else None
    Xfit = Xall[fit_idx] if fit_idx is not None else Xall
    sil_idx = torch.randperm(Xfit.shape[0], generator=gen)[:sil_sample].to(Xall.device)
    best = (None, 1, None)                          # (centroids, k, silhouette)
    for k in range(2, max_k + 1):
        if Xfit.shape[0] < k * min_cluster:
            break
        labels, C = spherical_kmeans(Xfit, k, seed=seed)
        full = (Xall @ C.T).argmax(1)
        if int(torch.bincount(full, minlength=k).min()) < min_cluster:
            continue
        s = silhouette(Xfit[sil_idx], labels[sil_idx], k)
        if s >= min_silhouette and (best[2] is None or s > best[2]):
            best = (C, k, s)
    if best[0] is None:
        C = torch.nn.functional.normalize(Xall.mean(0, keepdim=True), dim=1)
        return torch.zeros(n, dtype=torch.long, device=Xall.device), C, 1, None
    C = best[0]
    return (Xall @ C.T).argmax(1), C, best[1], best[2]


# ---- pool ---------------------------------------------------------------------------------------------------------------------

def signals(T: Tokens, i: int) -> Optional[list[str]]:
    if T.numeral[i]:
        return None
    out = []
    nap = T.nap[i]
    if nap is not None and 0.3 <= nap <= 0.9:
        out.append("nap")
    if T.top_cos[i] is not None and T.top_cos[i] < 0.5:
        out.append("weak")
    if T.nocand[i]:
        out.append("nocand")
    if T.margin[i] is not None and T.margin[i] < 0.2:
        out.append("margin")
    return out


def select_pool(T: Tokens, group_of, eligible: list[int], n: int, per_group: int = 2, per_work: Optional[int] = None, floor: int = 10, seed: int = 20261204) -> list[int]:
    """Spread over families (a floor each, the rest by eligible share), then over surface-clusters (one per group before any second, at most per_group),
    then over works (the least-used work first, at most per_work), the strongest signals first within a group."""
    rng = random.Random(seed)
    per_work = per_work or max(20, n // 50)
    by_family = collections.defaultdict(lambda: collections.defaultdict(list))
    for i in eligible:
        by_family[T.family[i]][group_of(i)].append(i)
    total = len(eligible)
    alloc = {f: min(sum(len(v) for v in g.values()), floor + round(max(0, n - floor * len(by_family)) * sum(len(v) for v in g.values()) / total))
             for f, g in by_family.items()}
    work_used = collections.Counter()
    taken = collections.Counter()                  # per surface-cluster over the whole pool (a group can span families)
    chosen, chosen_s = [], set()
    for fam in sorted(by_family, key=lambda f: sum(len(v) for v in by_family[f].values())):
        groups = by_family[fam]
        order = list(groups)
        rng.shuffle(order)
        for g in order:
            rng.shuffle(groups[g])
            groups[g].sort(key=lambda i: -sum(WEIGHT[s] for s in signals(T, i)))
        got = 0
        for _round in range(per_group):
            for g in order:
                if got >= alloc[fam]:
                    break
                if taken[g] > _round or taken[g] >= per_group:
                    continue
                pick = None
                for i in sorted(groups[g], key=lambda i: work_used[T.title[i]]):
                    if work_used[T.title[i]] < per_work and i not in chosen_s:
                        pick = i
                        break
                if pick is None:
                    continue
                chosen.append(pick); chosen_s.add(pick); taken[g] += 1; work_used[T.title[pick]] += 1; got += 1
    return chosen

