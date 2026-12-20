"""Depth-matched comparison: does per-query adaptivity beat a fixed depth that
costs the same on average?  Also reports Spearman/MAE of the predicted knee."""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
from scipy import stats

from . import adaptive, packing, qpp
from .data import load_beir
from .retrieval import BM25, TfidfCosine
from .run_experiments import MAX_DEPTH, build_ranking, knee_targets, query_feature_matrix


def er_at_depth(coll, top_idx, top_sc, qids, vecs, k: int, m: int = 5) -> float:
    outs = []
    for qi, qid in enumerate(qids):
        kk = min(k, MAX_DEPTH)
        cand = top_idx[qi, :kk]
        sel = packing.select_aer(top_sc[qi, :kk], vecs[cand], m)
        gold = coll.gold_ids(qid)
        pids = {coll.doc_ids[int(i)] for i in cand[sel]}
        outs.append(len(pids & gold) / max(len(gold), 1))
    return float(np.mean(outs))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="results")
    ap.add_argument("--datasets", nargs="*", default=["scifact", "nfcorpus", "arguana", "scidocs", "fiqa"])
    args = ap.parse_args()
    grid = [5, 7, 10, 15, 20, 30, 50, 100]
    out_path = os.path.join(args.out, "depth_matched.json")
    results = json.load(open(out_path)) if os.path.exists(out_path) else {}
    for name in args.datasets:
        if not os.path.isdir(os.path.join(args.data, name)):
            continue
        coll = load_beir(args.data, name)
        qids = sorted(coll.queries)
        queries = [coll.queries[q] for q in qids]
        bm25 = BM25(coll.doc_tokens)
        bm25.idf_lookup = {t: float(bm25.idf[j]) for t, j in bm25.vocab.token2id.items()}
        top_idx, top_sc, _ = build_ranking(bm25, queries)
        vecs = TfidfCosine(coll.doc_tokens).doc_w
        feats = query_feature_matrix(coll, bm25, queries, top_idx, top_sc)
        targets = knee_targets(top_idx, qids, coll)
        pred = adaptive.fit_predict_cv(feats, targets, kind="hgb")
        fixed = {k: er_at_depth(coll, top_idx, top_sc, qids, vecs, k) for k in grid}
        # ER of the adaptive policy itself
        er_adapt = []
        for qi, qid in enumerate(qids):
            k = int(pred[qi])
            cand = top_idx[qi, :k]
            sel = packing.select_aer(top_sc[qi, :k], vecs[cand], 5)
            gold = coll.gold_ids(qid)
            pids = {coll.doc_ids[int(i)] for i in cand[sel]}
            er_adapt.append(len(pids & gold) / max(len(gold), 1))
        results[name] = {
            "fixed_er": fixed,
            "adaptive_er": float(np.mean(er_adapt)),
            "adaptive_depth": float(pred.mean()),
            "oracle_depth": float(targets.mean()),
            "spearman": float(stats.spearmanr(pred, targets).statistic),
            "mae": float(np.abs(pred - targets).mean()),
            "r2": float(1 - ((pred - targets) ** 2).sum() / ((targets - targets.mean()) ** 2).sum()),
        }
        # matched-cost fixed depth: interpolate the fixed grid at the adaptive mean depth
        dep = results[name]["adaptive_depth"]
        ks = np.array(grid, dtype=float)
        ers = np.array([fixed[k] for k in grid])
        results[name]["fixed_matched_er"] = float(np.interp(dep, ks, ers))
        print(name, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in results[name].items()
                     if not isinstance(v, dict)}, flush=True)
        print("   fixed:", {k: round(v, 3) for k, v in fixed.items()}, flush=True)
        with open(out_path, "w") as fh:
            json.dump(results, fh, indent=1)


if __name__ == "__main__":
    main()