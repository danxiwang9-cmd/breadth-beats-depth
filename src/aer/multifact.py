"""Multi-fact evidence selection benchmark.

BEIR queries are mostly single-fact: one supporting passage per query, so any
selector that returns the top five passages already saturates evidence recall.
An agent memory, however, is interrogated with requests that need several
disjoint facts at once ("what did we agree on pricing *and* on the deadline?").

We therefore construct composite queries from real ones: sample ``n_facts``
distinct queries, concatenate their texts, and take the union of their relevance
judgements as the gold set. Retrieval is run on the composite string with the
same retriever; nothing else changes. This is a controlled stress test of
\emph{coverage}, not a new dataset: the underlying passages and judgements are
the original ones.
"""
from __future__ import annotations

import argparse
import json
import os
import random

import numpy as np

from . import metrics, packing
from .data import Collection, load_beir
from .retrieval import BM25, TfidfCosine
from .run_experiments import DATASETS, build_ranking


def make_composite(coll: Collection, n_facts: int = 2, n_items: int = 300, seed: int = 0):
    rng = random.Random(seed)
    qids = [q for q in sorted(coll.queries) if coll.gold_ids(q)]
    rng.shuffle(qids)
    groups = []
    i = 0
    while i + n_facts <= len(qids) and len(groups) < n_items:
        g = qids[i:i + n_facts]
        i += n_facts
        # require the sub-queries to be about different things (disjoint gold sets)
        golds = [coll.gold_ids(q) for q in g]
        if any(golds[a] & golds[b] for a in range(len(g)) for b in range(a + 1, len(g))):
            continue
        groups.append(g)
    return groups


def evaluate(coll: Collection, groups, top_idx, top_sc, vecs, budgets, seed: int = 0):
    out = {}
    tok_len = [len(t) for t in coll.doc_tokens]
    for m in budgets:
        for name in ("topm", "mmr", "aer"):
            er, acov, red, tok = [], [], [], []
            for gi, g in enumerate(groups):
                golds = [coll.gold_ids(q) for q in g]
                union = set().union(*golds)
                cand = top_idx[gi]
                sc = top_sc[gi]
                V = vecs[cand]
                kw = {"lam": 0.7} if name == "mmr" else ({"beta": 0.35, "tau": 0.55, "pool": 50}
                                                         if name == "aer" else {})
                sel = packing.SELECTORS[name](sc, V, m, **kw)
                picked = [coll.doc_ids[int(i)] for i in cand[sel]]
                pset = set(picked)
                er.append(len(pset & union) / max(len(union), 1))
                acov.append(np.mean([1.0 if pset & gset else 0.0 for gset in golds]))
                red.append(metrics.mean_pairwise_cosine(V[sel].toarray()))
                tok.append(float(sum(tok_len[int(i)] for i in cand[sel])))
            key = f"{name}-{m}"
            out[key] = {
                "er": float(np.mean(er)), "aspect_cov": float(np.mean(acov)),
                "redundancy": float(np.mean(red)), "tokens": float(np.mean(tok)),
                "per_query_er": er, "per_query_aspect": acov,
            }
    return out


def run(name: str, data_root: str, n_facts: int, budgets=(2, 3, 4, 5, 8), n_items: int = 300):
    coll = load_beir(data_root, name)
    groups = make_composite(coll, n_facts=n_facts, n_items=n_items)
    queries = [" ".join(coll.queries[q] for q in g) for g in groups]
    bm25 = BM25(coll.doc_tokens, k1=0.9, b=0.4)
    top_idx, top_sc, _ = build_ranking(bm25, queries)
    tfidf = TfidfCosine(coll.doc_tokens)
    res = evaluate(coll, groups, top_idx, top_sc, tfidf.doc_w, budgets)
    # sanity: how much recall does the pool itself carry
    pool = []
    for gi, g in enumerate(groups):
        union = set().union(*[coll.gold_ids(q) for q in g])
        ranked = [coll.doc_ids[int(i)] for i in top_idx[gi]]
        pool.append(metrics.recall_at_k(ranked, union, 100))
    res["_meta"] = {"n_facts": n_facts, "n_items": len(groups),
                    "pool_recall@100": float(np.mean(pool))}
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="results")
    ap.add_argument("--datasets", nargs="*", default=DATASETS)
    ap.add_argument("--facts", type=int, nargs="+", default=[2, 3])
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    for name in args.datasets:
        for nf in args.facts:
            path = os.path.join(args.out, f"multifact{nf}_{name}.json")
            if os.path.exists(path):
                print(f"[skip] {name} facts={nf}")
                continue
            print(f"[run ] {name} facts={nf}", flush=True)
            res = run(name, args.data, nf)
            with open(path, "w") as fh:
                json.dump(res, fh, indent=1)
            print("   ", {k: round(v["er"], 3) for k, v in res.items() if not k.startswith("_")})


if __name__ == "__main__":
    main()