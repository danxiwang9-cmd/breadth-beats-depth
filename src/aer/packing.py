"""Evidence-pack constructors: fixed top-m, threshold, MMR and the proposed
aspect-coverage submodular packer (AER)."""
from __future__ import annotations

import numpy as np


def _norm(scores: np.ndarray) -> np.ndarray:
    lo, hi = float(scores.min()), float(scores.max())
    if hi - lo < 1e-12:
        return np.ones_like(scores)
    return (scores - lo) / (hi - lo)


def select_topm(scores: np.ndarray, vecs, m: int, **_) -> np.ndarray:
    return np.arange(min(m, len(scores)))


def select_threshold(scores: np.ndarray, vecs, m: int, alpha: float = 0.5, **_) -> np.ndarray:
    keep = np.where(scores >= alpha * scores[0])[0]
    if keep.size >= m:
        return keep[:m]
    idx = list(keep)
    for j in range(len(scores)):
        if len(idx) >= m:
            break
        if j not in idx:
            idx.append(j)
    return np.asarray(idx[:m], dtype=int)


def select_mmr(scores: np.ndarray, vecs, m: int, lam: float = 0.7, **_) -> np.ndarray:
    n = min(len(scores), 200)
    rel = _norm(scores[:n])
    sim = (vecs[:n] @ vecs[:n].T).toarray()
    selected: list[int] = [int(np.argmax(rel))]
    while len(selected) < min(m, n):
        best, best_gain = -1, -1e9
        for j in range(n):
            if j in selected:
                continue
            redundancy = float(sim[j, selected].max())
            gain = lam * rel[j] - (1.0 - lam) * redundancy
            if gain > best_gain:
                best, best_gain = j, gain
        selected.append(best)
    return np.asarray(selected, dtype=int)


def _leader_clusters(sim: np.ndarray, pool: int, tau: float) -> list[int]:
    leaders: list[int] = []
    for i in range(min(pool, sim.shape[0])):
        if not leaders or sim[i, leaders].max() < tau:
            leaders.append(i)
    return leaders


def select_aer(scores: np.ndarray, vecs, m: int, beta: float = 0.35, tau: float = 0.55,
               pool: int = 10, **_) -> np.ndarray:
    """Aspect-coverage packer.

    Greedily maximises ``(1-beta) * coverage + beta * relevance`` where coverage is
    a weighted facility-location function over query-aspect leaders mined from the
    top-``pool`` pseudo-relevant passages.
    """
    n = min(len(scores), 200)
    rel = _norm(scores[:n])
    sim = (vecs[:n] @ vecs[:n].T).toarray()
    leaders = _leader_clusters(sim, pool, tau)
    if not leaders:
        return select_topm(scores, vecs, m)
    assign = np.argmax(sim[:, leaders], axis=1)
    w = np.zeros(len(leaders))
    for j in range(n):
        w[assign[j]] += rel[j]
    if w.sum() <= 0:
        w = np.ones_like(w)
    w = w / w.sum()
    covered = np.zeros(len(leaders))
    selected: list[int] = []
    while len(selected) < min(m, n):
        best, best_gain = -1, -1e9
        for j in range(n):
            if j in selected:
                continue
            gains = np.maximum(sim[j, leaders] - covered, 0.0)
            cov = float((w * gains).sum())
            gain = (1.0 - beta) * cov + beta * rel[j]
            if gain > best_gain:
                best, best_gain = j, gain
        selected.append(best)
        covered = np.maximum(covered, sim[best, leaders])
    return np.asarray(selected, dtype=int)


def select_random(scores: np.ndarray, vecs, m: int, seed: int = 0, **_) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = min(len(scores), 200)
    return np.sort(rng.choice(n, size=min(m, n), replace=False))


SELECTORS = {
    "topm": select_topm,
    "threshold": select_threshold,
    "mmr": select_mmr,
    "aer": select_aer,
    "random": select_random,
}