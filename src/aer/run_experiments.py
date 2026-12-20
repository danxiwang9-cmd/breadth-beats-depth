"""Main experiment runner.

For every BEIR collection we build a first-stage BM25 ranking, then evaluate
(1) evidence packs built under a fixed passage budget and (2) adaptive-depth
policies that decide how many candidates to fetch before packing.

Run:  python -m aer.run_experiments --data data --out results
"""
from __future__ import annotations

import argparse
import json
import os
import random
import time

import numpy as np

from . import adaptive, metrics, packing, qpp
from .data import Collection, load_beir, origin_id, tokenize
from .retrieval import BM25, TfidfCosine

MAX_DEPTH = 100
BUDGETS = [3, 5, 10]
DATASETS = ["scifact", "nfcorpus", "scidocs", "arguana", "fiqa"]
STRESS_LEVELS = (0, 1, 2, 4)


def build_ranking(model, queries: list[str], depth: int = MAX_DEPTH):
    """Top-``depth`` document ids/scores per query, memory-safe for large banks."""
    if hasattr(model, "topk"):
        idx, sc = model.topk(queries, depth)
        return idx, sc, None
    scores = model.score(queries)
    depth = min(depth, scores.shape[1])
    idx = np.argpartition(-scores, depth - 1, axis=1)[:, :depth]
    rows = np.arange(scores.shape[0])[:, None]
    part = scores[rows, idx]
    order = np.argsort(-part, axis=1)
    return idx[rows, order], part[rows, order], None


def pack_and_measure(coll: Collection, vecs, top_idx, top_sc, qids, m: int,
                     method: str, budget: int = MAX_DEPTH, **kw):
    """Return per-query arrays for one selector under passage budget ``m``."""
    er, hit, red, tok = [], [], [], []
    tok_len = [len(t) for t in coll.doc_tokens]
    for qi, qid in enumerate(qids):
        k = min(budget, top_idx.shape[1])
        cand = top_idx[qi, :k]
        sc = top_sc[qi, :k]
        V = vecs[cand]
        sel = packing.SELECTORS[method](sc, V, m, **kw)
        picked = cand[sel]
        picked_ids = [origin_id(coll.doc_ids[int(i)]) for i in picked]
        gold = coll.gold_ids(qid)
        er.append(len(set(picked_ids) & gold) / max(len(gold), 1))
        hit.append(1.0 if set(picked_ids) & gold else 0.0)
        red.append(metrics.mean_pairwise_cosine(V[sel].toarray()))
        tok.append(float(sum(tok_len[int(i)] for i in picked)))
    return {
        "er": np.asarray(er), "hit": np.asarray(hit),
        "redundancy": np.asarray(red), "tokens": np.asarray(tok),
    }


def query_feature_matrix(coll: Collection, bm25: BM25, queries: list[str], top_idx, top_sc):
    corpus_df: dict[str, float] = {}
    for toks in coll.doc_tokens:
        for t in toks:
            corpus_df[t] = corpus_df.get(t, 0.0) + 1.0
    feats = []
    for qi, q in enumerate(queries):
        prf = top_idx[qi, :5]
        prf_tokens = [coll.doc_tokens[int(i)] for i in prf]
        feats.append(
            qpp.query_features(
                top_sc[qi], q, bm25.idf_lookup, corpus_df, bm25.n_docs, prf, prf_tokens
            )
        )
    return np.vstack(feats)


def knee_targets(top_idx, qids, coll: Collection, depths=(5, 10, 20, 30, 50, 70, 100), rho=0.05):
    out = []
    for qi, qid in enumerate(qids):
        gold = coll.gold_ids(qid)
        ranked_ids = [coll.doc_ids[int(i)] for i in top_idx[qi]]
        rec = np.asarray([metrics.recall_at_k(ranked_ids, gold, d) for d in depths])
        out.append(adaptive.knee_target(rec, np.asarray(depths), rho))
    return np.asarray(out, dtype=float)


def evaluate_ranking(top_idx, top_sc, qids, coll: Collection):
    ndcg, rec10, rec100, mrr = [], [], [], []
    for qi, qid in enumerate(qids):
        ranked = [coll.doc_ids[int(i)] for i in top_idx[qi]]
        rel = coll.qrels[qid]
        gold = coll.gold_ids(qid)
        ndcg.append(metrics.ndcg_at_k(ranked, rel, 10))
        rec10.append(metrics.recall_at_k(ranked, gold, 10))
        rec100.append(metrics.recall_at_k(ranked, gold, 100))
        mrr.append(metrics.mrr_at_k(ranked, gold, 10))
    return {
        "ndcg@10": float(np.mean(ndcg)),
        "recall@10": float(np.mean(rec10)),
        "recall@100": float(np.mean(rec100)),
        "mrr@10": float(np.mean(mrr)),
    }


def run_depth_policies(feats, targets, top_idx, top_sc, qids, coll, vecs, m=5):
    """Evaluate each depth policy via (a) achieved pool recall and (b) downstream
    AER pack quality under a passage budget of ``m``."""
    policies = {
        "fixed-10": np.full(len(qids), 10.0),
        "fixed-20": np.full(len(qids), 20.0),
        "fixed-50": np.full(len(qids), 50.0),
        "fixed-100": np.full(len(qids), 100.0),
        "score-threshold": np.clip(
            np.asarray([int(np.sum(sc >= 0.5 * sc[0])) for sc in top_sc]), 5, 100
        ).astype(float),
        "sigma-max": adaptive.sigma_max_policy(feats),
        "ridge (CV)": adaptive.fit_predict_cv(feats, targets, kind="ridge"),
        "AER-depth (ours)": adaptive.fit_predict_cv(feats, targets, kind="hgb"),
    }
    out = {}
    for name, ks in policies.items():
        pool_rec, er, tok = [], [], []
        for qi, qid in enumerate(qids):
            k = int(min(max(ks[qi], 5), MAX_DEPTH))
            gold = coll.gold_ids(qid)
            ranked = [coll.doc_ids[int(i)] for i in top_idx[qi, :k]]
            pool_rec.append(metrics.recall_at_k(ranked, gold, k))
            cand = top_idx[qi, :k]
            sel = packing.select_aer(top_sc[qi, :k], vecs[cand], m)
            picked = cand[sel]
            picked_ids = [origin_id(coll.doc_ids[int(i)]) for i in picked]
            er.append(len(set(picked_ids) & gold) / max(len(gold), 1))
            tok.append(float(sum(len(coll.doc_tokens[int(i)]) for i in picked)))
        out[name] = {
            "mean_depth": float(np.mean(ks)),
            "pool_recall": float(np.mean(pool_rec)),
            f"er@{m}": float(np.mean(er)),
            "pack_tokens": float(np.mean(tok)),
            "per_query_er": np.asarray(er),
            "per_query_depth": np.asarray(ks),
        }
    out["oracle-knee"] = {
        "mean_depth": float(np.mean(targets)),
        "pool_recall": float(
            np.mean([
                metrics.recall_at_k([coll.doc_ids[int(i)] for i in top_idx[qi, : int(targets[qi])]],
                                    coll.gold_ids(qid), int(targets[qi]))
                for qi, qid in enumerate(qids)
            ])
        ),
    }
    return out


def augment_with_duplicates(coll: Collection, copies: int, drop: float = 0.12, seed: int = 0):
    """Create a memory bank in which every passage has ``copies`` near-duplicate
    variants (10-15% of tokens dropped), emulating redundant agent memory."""
    rng = random.Random(seed)
    doc_ids = list(coll.doc_ids)
    doc_texts = list(coll.doc_texts)
    for i, toks in enumerate(coll.doc_tokens):
        for c in range(copies):
            kept = [t for t in toks if rng.random() > drop]
            if not kept:
                kept = toks[:1]
            doc_ids.append(f"{coll.doc_ids[i]}#dup{c}")
            doc_texts.append(" ".join(kept))
    return doc_ids, doc_texts


def run_dataset(name: str, data_root: str):
    t0 = time.time()
    coll = load_beir(data_root, name)
    qids = sorted(coll.queries)
    queries = [coll.queries[q] for q in qids]
    bm25 = BM25(coll.doc_tokens, k1=0.9, b=0.4)
    bm25.idf_lookup = {t: float(bm25.idf[j]) for t, j in bm25.vocab.token2id.items()}
    tfidf = TfidfCosine(coll.doc_tokens)
    top_idx, top_sc, _ = build_ranking(bm25, queries)
    res = {"n_docs": len(coll.doc_ids), "n_queries": len(qids)}
    res["bm25"] = evaluate_ranking(top_idx, top_sc, qids, coll)

    feats = query_feature_matrix(coll, bm25, queries, top_idx, top_sc)
    targets = knee_targets(top_idx, qids, coll)
    res["depth_target_stats"] = {
        "mean": float(targets.mean()), "median": float(np.median(targets)),
        "p90": float(np.percentile(targets, 90)),
    }

    # ---- evidence packing under a fixed budget -------------------------------
    tfidf_docs = tfidf.doc_w
    packing_cfgs = []
    for m in BUDGETS:
        packing_cfgs += [
            (f"top-{m}", "topm", m, {}),
            (f"threshold-{m}", "threshold", m, {"alpha": 0.5}),
            (f"MMR-{m}", "mmr", m, {"lam": 0.7}),
            (f"AER-{m}", "aer", m, {"beta": 0.35, "tau": 0.55, "pool": 10}),
            (f"random-{m}", "random", m, {"seed": 0}),
        ]
    pack_res = {}
    for label, method, m, kw in packing_cfgs:
        r = pack_and_measure(coll, tfidf_docs, top_idx, top_sc, qids, m, method, **kw)
        pack_res[label] = {
            "er": float(r["er"].mean()), "hit": float(r["hit"].mean()),
            "redundancy": float(r["redundancy"].mean()), "tokens": float(r["tokens"].mean()),
            "per_query_er": r["er"].tolist(),
        }
    res["packing"] = pack_res

    # ---- ablations at budget 5 ----------------------------------------------
    abl = {}
    for lam in (0.5, 0.7, 0.9):
        r = pack_and_measure(coll, tfidf_docs, top_idx, top_sc, qids, 5, "mmr", lam=lam)
        abl[f"MMR lam={lam}"] = {"er@5": float(r["er"].mean()), "redundancy": float(r["redundancy"].mean())}
    for beta in (0.0, 0.2, 0.35, 0.5, 0.7, 1.0):
        r = pack_and_measure(coll, tfidf_docs, top_idx, top_sc, qids, 5, "aer", beta=beta, tau=0.55)
        abl[f"AER beta={beta}"] = {"er@5": float(r["er"].mean()), "redundancy": float(r["redundancy"].mean())}
    for tau in (0.4, 0.55, 0.7):
        r = pack_and_measure(coll, tfidf_docs, top_idx, top_sc, qids, 5, "aer", beta=0.35, tau=tau)
        abl[f"AER tau={tau}"] = {"er@5": float(r["er"].mean()), "redundancy": float(r["redundancy"].mean())}
    for pool in (5, 10, 20):
        r = pack_and_measure(coll, tfidf_docs, top_idx, top_sc, qids, 5, "aer", beta=0.35, tau=0.55, pool=pool)
        abl[f"AER pool={pool}"] = {"er@5": float(r["er"].mean()), "redundancy": float(r["redundancy"].mean())}
    for m in BUDGETS:
        r = pack_and_measure(coll, tfidf_docs, top_idx, top_sc, qids, m, "aer", beta=0.35, tau=0.55)
        abl[f"AER budget={m}"] = {"er": float(r["er"].mean()), "redundancy": float(r["redundancy"].mean())}
    res["ablations"] = abl

    # ---- adaptive depth -----------------------------------------------------
    depth = run_depth_policies(feats, targets, top_idx, top_sc, qids, coll, tfidf_docs, m=5)
    res["depth"] = {
        k: {kk: vv for kk, vv in v.items() if not kk.startswith("per_query")}
        for k, v in depth.items()
    }
    res["depth_per_query"] = {
        k: np.asarray(v.get("per_query_er", []), dtype=float).tolist() for k, v in depth.items()
    }

    # ---- second retriever (TF-IDF cosine) for model-agnosticism -------------
    t2_idx, t2_sc, _ = build_ranking(tfidf, queries)
    res["tfidf"] = evaluate_ranking(t2_idx, t2_sc, qids, coll)
    res["packing_tfidf"] = {}
    for m in (5,):
        for label, method, kw in [("top", "topm", {}), ("MMR", "mmr", {"lam": 0.7}),
                                  ("AER", "aer", {"beta": 0.35, "tau": 0.55})]:
            r = pack_and_measure(coll, tfidf_docs, t2_idx, t2_sc, qids, m, method, **kw)
            res["packing_tfidf"][f"{label}-{m}"] = {"er": float(r["er"].mean()),
                                                    "redundancy": float(r["redundancy"].mean())}

    # ---- redundancy stress test --------------------------------------------
    stress = {}
    for copies in STRESS_LEVELS:
        if copies == 0:
            sub = coll
        else:
            ids, texts = augment_with_duplicates(coll, copies)
            sub = Collection(name=coll.name, doc_ids=ids, doc_texts=texts,
                             queries=coll.queries, qrels=coll.qrels)
        b2 = BM25(sub.doc_tokens)
        i2, s2, _ = build_ranking(b2, queries)
        tfidf2 = TfidfCosine(sub.doc_tokens)
        entry = {}
        for label, method, kw in [("top", "topm", {}), ("MMR", "mmr", {"lam": 0.7}),
                                  ("AER", "aer", {"beta": 0.35, "tau": 0.55})]:
            r = pack_and_measure(sub, tfidf2.doc_w, i2, s2, qids, 5, method, **kw)
            entry[label] = {"er@5": float(r["er"].mean()), "redundancy": float(r["redundancy"].mean()),
                            "per_query_er": r["er"].tolist()}
        entry["n_docs"] = len(sub.doc_ids)
        stress[f"dups={copies}"] = entry
        del b2, sub
    res["stress"] = stress
    res["runtime_sec"] = round(time.time() - t0, 1)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="results")
    ap.add_argument("--datasets", nargs="*", default=DATASETS)
    ap.add_argument("--max-dups", type=int, default=4,
                    help="cap on the redundancy-stress duplication factor (memory heavy on large corpora)")
    args = ap.parse_args()
    global STRESS_LEVELS
    STRESS_LEVELS = tuple(c for c in (0, 1, 2, 4) if c <= args.max_dups)
    os.makedirs(args.out, exist_ok=True)
    for name in args.datasets:
        path = os.path.join(args.out, f"{name}.json")
        if os.path.exists(path):
            print(f"[skip] {name}")
            continue
        print(f"[run ] {name}", flush=True)
        res = run_dataset(name, args.data)
        with open(path, "w") as fh:
            json.dump(res, fh, indent=1)
        print(f"[done] {name} in {res['runtime_sec']}s  ndcg@10={res['bm25']['ndcg@10']:.4f}", flush=True)


if __name__ == "__main__":
    main()