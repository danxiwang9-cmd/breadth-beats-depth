"""Token-budgeted packing experiment, including the redundancy stress test."""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np

from . import metrics, tokenpack
from .data import Collection, load_beir, origin_id
from .retrieval import BM25, TfidfCosine
from .run_experiments import MAX_DEPTH, augment_with_duplicates, build_ranking

BUDGETS = [384, 768, 1536]
DUPS = [0, 1, 2, 4]


def run(name: str, data_root: str) -> dict:
    coll = load_beir(data_root, name)
    qids = sorted(coll.queries)
    queries = [coll.queries[q] for q in qids]
    out = {"n_docs": len(coll.doc_ids), "n_queries": len(qids), "levels": {}}
    for copies in DUPS:
        t0 = time.time()
        if copies == 0:
            sub = coll
        else:
            ids, texts = augment_with_duplicates(coll, copies)
            sub = Collection(name=coll.name, doc_ids=ids, doc_texts=texts,
                             queries=coll.queries, qrels=coll.qrels)
        bm25 = BM25(sub.doc_tokens)
        idx, sc, _ = build_ranking(bm25, queries)
        vecs = TfidfCosine(sub.doc_tokens).doc_w
        costs_all = np.asarray([len(t) for t in sub.doc_tokens], dtype=float)
        entry = {"n_docs": len(sub.doc_ids)}
        for budget in BUDGETS:
            for meth, kw in [("top", {}), ("mmr", {"lam": 0.7}), ("aer", {"beta": 0.35, "tau": 0.55, "pool": 30})]:
                er, hit, red, npass, used = [], [], [], [], []
                for qi, qid in enumerate(qids):
                    cand = idx[qi]
                    V = vecs[cand]
                    costs = costs_all[cand]
                    sel = tokenpack.FILLERS[meth](sc[qi], V, costs, budget, **kw)
                    picked = cand[sel]
                    gold = coll.gold_ids(qid)
                    pids = [origin_id(sub.doc_ids[int(i)]) for i in picked]
                    er.append(len(set(pids) & gold) / max(len(gold), 1))
                    hit.append(1.0 if set(pids) & gold else 0.0)
                    red.append(metrics.mean_pairwise_cosine(V[sel].toarray()) if len(sel) > 1 else 0.0)
                    npass.append(float(len(sel)))
                    used.append(float(costs[sel].sum()))
                entry[f"{meth}-{budget}"] = {
                    "er": float(np.mean(er)), "hit": float(np.mean(hit)),
                    "redundancy": float(np.mean(red)), "n_passages": float(np.mean(npass)),
                    "tokens_used": float(np.mean(used)), "per_query_er": er,
                }
        entry["runtime_sec"] = round(time.time() - t0, 1)
        out["levels"][f"dups={copies}"] = entry
        print(f"  {name} dups={copies} done ({entry['runtime_sec']}s)", flush=True)
        del bm25, vecs, sub
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="results")
    ap.add_argument("--datasets", nargs="*", default=["scifact", "nfcorpus", "arguana", "fiqa"])
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    for name in args.datasets:
        path = os.path.join(args.out, f"tokenbudget_{name}.json")
        if os.path.exists(path):
            print(f"[skip] {name}")
            continue
        print(f"[run ] {name}", flush=True)
        res = run(name, args.data)
        with open(path, "w") as fh:
            json.dump(res, fh, indent=1)


if __name__ == "__main__":
    main()