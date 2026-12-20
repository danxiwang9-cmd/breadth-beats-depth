"""Query performance prediction (QPP) features used by the adaptive-depth policy.

All features are computed from the ranked list returned by the first-stage
retriever plus the corpus term statistics, i.e. no relevance labels and no
external model are required at inference time.
"""
from __future__ import annotations

import numpy as np

from .data import tokenize

FEATURE_NAMES = [
    "score_std",      # sigma_max: spread of the top-10 scores
    "wig",            # normalised score spread (WIG)
    "top_gap",        # (s1 - s10) / s1
    "s10_over_s1",    # score ratio
    "score_entropy",  # entropy of the softmax over the top-20 scores
    "clarity",        # KL(PRF LM || corpus LM)
    "mean_idf",       # average IDF of the query terms
    "query_len",      # number of query tokens
    "score_mass",     # normalised sum of the top-10 scores
]


def query_features(scores: np.ndarray, query: str, idf_lookup, corpus_df: dict[str, float],
                   n_total_docs: int, prf_idx: np.ndarray, prf_tokens: list[list[str]]) -> np.ndarray:
    top = np.sort(scores)[::-1][:10]
    s1 = float(top[0]) if top.size else 0.0
    eps = 1e-9
    score_std = float(top.std())
    wig = score_std / (2.0 * max(abs(float(top.mean())), eps))
    top_gap = (s1 - float(top[min(9, top.size - 1)])) / max(s1, eps)
    ratio = float(top[min(9, top.size - 1)]) / max(s1, eps)
    top20 = np.sort(scores)[::-1][:20]
    p = np.exp(top20 - top20.max())
    p = p / max(p.sum(), eps)
    entropy = float(-(p * np.log(p + eps)).sum() / np.log(max(p.size, 2)))
    # query clarity: KL divergence between the PRF document model and the corpus model
    prf_counts: dict[str, float] = {}
    for toks in prf_tokens:
        for t in toks:
            prf_counts[t] = prf_counts.get(t, 0.0) + 1.0
    total = sum(prf_counts.values()) or 1.0
    vocab_size = max(len(corpus_df), 1)
    total_tokens = sum(corpus_df.values()) or 1.0
    clarity = 0.0
    for t, c in prf_counts.items():
        p_mle = c / total
        p_coll = (corpus_df.get(t, 0.0) + 1.0) / (total_tokens + vocab_size)
        clarity += p_mle * np.log(p_mle / p_coll)
    q_toks = [t for t in tokenize(query) if t in idf_lookup]
    mean_idf = float(np.mean([idf_lookup[t] for t in q_toks])) if q_toks else 0.0
    q_len = float(len(tokenize(query)))
    mass = float(top.sum()) / max(float(scores.sum()), eps)
    return np.asarray(
        [score_std, wig, top_gap, ratio, entropy, clarity, mean_idf, q_len, mass], dtype=np.float64
    )