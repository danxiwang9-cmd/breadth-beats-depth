"""Sensitivity of dedup-aware filling to the similarity threshold tau_d.

Fills aspect lists while skipping candidates whose cosine similarity to an already
packed passage exceeds tau_d, on a bank with c near-duplicate copies per entry.
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

from . import decomp
from .data import Collection, load_beir, origin_id
from .retrieval import BM25, TfidfCosine
from .run_experiments import augment_with_duplicates, build_ranking

THRESHOLDS = [0.70, 0.80, 0.85, 0.90, 0.95]


def run(name: str, data_root: str, copies: int = 3, budgets=(3, 5)) -> dict:
    coll = load_beir(data_root, name)
    groups = decomp.aspect_groups(coll, 2)
    ids, texts = augment_with_duplicates(coll, copies)
    sub = Collection(name=coll.name, doc_ids=ids, doc_texts=texts,
                     queries=coll.queries, qrels=coll.qrels)
    bm25 = BM25(sub.doc_tokens, k1=0.9, b=0.4)
    vecs = TfidfCosine(sub.doc_tokens).doc_w
    sub_qids = sorted({q for g in groups for q in g})
    sub_idx, sub_sc, _ = build_ranking(bm25, [coll.queries[q] for q in sub_qids])
    sub_pos = {q: i for i, q in enumerate(sub_qids)}
    out = {"copies": copies}
    for m in budgets:
        for tau in THRESHOLDS + [1.01]:  # 1.01 == no dedup at all
            decomp.DUP_THRESH = tau
            ers, reds = [], []
            for g in groups:
                golds = [coll.gold_ids(q) for q in g]
                union = set().union(*golds)
                lists = [(sub_idx[sub_pos[q]], sub_sc[sub_pos[q]]) for q in g]
                alloc = decomp.alloc_uniform(m, len(g))
                picked = decomp.fill_aspects(lists, alloc, m, vecs, dedup=True)
                pids = {origin_id(sub.doc_ids[i]) for i in picked}
                ers.append(len(pids & union) / max(len(union), 1))
                if len(picked) > 1:
                    reds.append(decomp.metrics.mean_pairwise_cosine(vecs[picked].toarray()))
                else:
                    reds.append(0.0)
            key = "no-dedup" if tau > 1 else "%.2f" % tau
            out["m=%d/%s" % (m, key)] = {"er": float(np.mean(ers)),
                                        "redundancy": float(np.mean(reds))}
            print("  %s m=%d tau=%s ER=%.3f red=%.3f" % (name, m, key, np.mean(ers), np.mean(reds)),
                  flush=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="results")
    ap.add_argument("--datasets", nargs="*", default=["scifact", "nfcorpus", "arguana"])
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    out_path = os.path.join(args.out, "dedup_threshold.json")
    res = json.load(open(out_path)) if os.path.exists(out_path) else {}
    for name in args.datasets:
        print("[run ]", name, flush=True)
        res[name] = run(name, args.data)
    with open(out_path, "w") as fh:
        json.dump(res, fh, indent=1)


if __name__ == "__main__":
    main()