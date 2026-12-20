"""Retrieval and evidence-pack metrics."""
from __future__ import annotations

import numpy as np


def dcg(rels: list[float]) -> float:
    rels = np.asarray(rels, dtype=np.float64)
    if rels.size == 0:
        return 0.0
    disc = 1.0 / np.log2(np.arange(2, rels.size + 2))
    return float(((2**rels - 1) * disc).sum())


def ndcg_at_k(ranked: list[str], rels: dict[str, int], k: int = 10) -> float:
    gains = [rels.get(d, 0) for d in ranked[:k]]
    ideal = sorted((r for r in rels.values() if r > 0), reverse=True)[:k]
    idcg = dcg(ideal)
    return dcg(gains) / idcg if idcg > 0 else 0.0


def recall_at_k(ranked: list[str], gold: set[str], k: int) -> float:
    if not gold:
        return 0.0
    return len(set(ranked[:k]) & gold) / len(gold)


def hit_at_k(ranked: list[str], gold: set[str], k: int) -> float:
    return 1.0 if set(ranked[:k]) & gold else 0.0


def mrr_at_k(ranked: list[str], gold: set[str], k: int = 10) -> float:
    for i, d in enumerate(ranked[:k]):
        if d in gold:
            return 1.0 / (i + 1)
    return 0.0


def mean_pairwise_cosine(rows: np.ndarray) -> float:
    """Mean off-diagonal cosine among the rows of an (n, d) unit-norm matrix."""
    n = rows.shape[0]
    if n < 2:
        return 0.0
    sim = rows @ rows.T
    iu = np.triu_indices(n, k=1)
    return float(sim[iu].mean())


def summarize(values: list[float]) -> tuple[float, float]:
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return 0.0, 0.0
    return float(arr.mean()), float(arr.std(ddof=1) / max(np.sqrt(arr.size), 1e-12))