"""Token-budgeted evidence packing.

Slot budgets ($m$ passages) are the interface of classical retrieval; agent
prompts are bounded by \emph{tokens}. Under a token budget a redundant pack does
not merely waste relevance, it wastes budget: five restatements of one paragraph
cost five paragraphs' worth of tokens and still cover a single fact.

We implement three fill strategies that stop when the next passage no longer fits:
rank-order filling (what an agent does today), MMR filling, and cost-aware
aspect-coverage filling (AER), where the greedy criterion is marginal gain per
token.
"""
from __future__ import annotations

import numpy as np

from .packing import _leader_clusters, _norm


def _greedy_fill(n: int, fits, score_fn, costs: np.ndarray, budget: float):
    chosen: list[int] = []
    used = 0.0
    while True:
        best, best_val = -1, -np.inf
        for j in range(n):
            if j in chosen or not fits(j):
                continue
            if used + costs[j] > budget:
                continue
            val = score_fn(j)
            if val > best_val:
                best, best_val = j, val
        if best < 0:
            break
        chosen.append(best)
        used += costs[best]
    return np.asarray(chosen, dtype=int)


def fill_top(scores, vecs, costs, budget, **_):
    return _greedy_fill(len(scores), lambda j: True, lambda j: scores[j], costs, budget)


def fill_mmr(scores, vecs, costs, budget, lam: float = 0.7, **_):
    rel = _norm(scores)
    sim = (vecs @ vecs.T).toarray()
    chosen: list[int] = []
    n = len(scores)

    def gain(j: int) -> float:
        red = max((sim[j, c] for c in chosen), default=0.0)
        return lam * rel[j] - (1.0 - lam) * red

    used = 0.0
    while True:
        best, best_val = -1, -np.inf
        for j in range(n):
            if j in chosen or used + costs[j] > budget:
                continue
            val = gain(j)
            if val > best_val:
                best, best_val = j, val
        if best < 0:
            break
        chosen.append(best)
        used += costs[best]
    return np.asarray(chosen, dtype=int)


def fill_aer(scores, vecs, costs, budget, beta: float = 0.35, tau: float = 0.55,
             pool: int = 30, cost_power: float = 1.0, **_):
    """Cost-aware facility-location filling: maximise (marginal gain)/cost."""
    n = len(scores)
    rel = _norm(scores)
    sim = (vecs @ vecs.T).toarray()
    leaders = _leader_clusters(sim, pool, tau)
    if not leaders:
        return fill_top(scores, vecs, costs, budget)
    assign = np.argmax(sim[:, leaders], axis=1)
    w = np.zeros(len(leaders))
    for j in range(n):
        w[assign[j]] += rel[j]
    w = w / max(w.sum(), 1e-9)
    covered = np.zeros(len(leaders))
    chosen: list[int] = []
    used = 0.0
    while True:
        best, best_val = -1, -np.inf
        for j in range(n):
            if j in chosen or used + costs[j] > budget:
                continue
            cov = float((w * np.maximum(sim[j, leaders] - covered, 0.0)).sum())
            gain = (1.0 - beta) * cov + beta * rel[j]
            val = gain / max(costs[j], 1.0) ** cost_power
            if val > best_val:
                best, best_val = j, val
        if best < 0:
            break
        chosen.append(best)
        covered = np.maximum(covered, sim[best, leaders])
        used += costs[best]
    return np.asarray(chosen, dtype=int)


FILLERS = {"top": fill_top, "mmr": fill_mmr, "aer": fill_aer}