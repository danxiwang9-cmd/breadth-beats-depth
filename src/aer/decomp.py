"""Budgeted evidence assembly for multi-aspect requests.

Pipeline studied in the paper:

    request -> A aspect queries  (produced by any planner; given here by construction)
            -> per-aspect ranking r_a
            -> budget allocation m_a  (sum m_a = m)
            -> dedup-aware filling of each aspect list
            -> evidence pack S with |S| = m

Methods compared
    concat        top-m of a ranking produced by concatenating the aspect queries
    concat_pack   AER packing over the concatenated ranking
    uniform       m split evenly across aspects
    uniform_dedup as above, but each aspect list is traversed skipping near-duplicates
                  of already-selected passages (DAP)
    knee          allocation proportional to per-aspect predicted knee depth
    oracle_alloc  allocation proportional to the true number of relevant passages
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np

from . import adaptive, metrics, packing, qpp
from .data import Collection, load_beir, origin_id
from .retrieval import BM25, TfidfCosine
from .run_experiments import augment_with_duplicates, build_ranking, knee_targets

def augment_bank(coll, copies: int, drop: float = 0.12, seed: int = 0):
    """Memory-bank with ``copies`` near-duplicate variants per entry.

    Token lists are built from the already tokenised passages so the duplicated
    bank shares string objects instead of re-tokenising four times the text.
    """
    import random
    rng = random.Random(seed)
    ids = list(coll.doc_ids)
    toks = list(coll.doc_tokens)
    for i, t in enumerate(coll.doc_tokens):
        for c in range(copies):
            kept = [x for x in t if rng.random() > drop]
            if not kept:
                kept = t[:1]
            ids.append("%s#dup%d" % (coll.doc_ids[i], c))
            toks.append(kept)
    return ids, toks


TOP_K = 100
BUDGETS = [2, 3, 4, 5, 6]
DUP_LEVELS = [0, 3]
DUP_THRESH = 0.85


def aspect_groups(coll: Collection, n_facts: int, n_items: int = 300, seed: int = 0):
    """Deterministic sampling of disjoint aspect tuples (see multifact.py)."""
    import random
    rng = random.Random(seed)
    qids = [q for q in sorted(coll.queries) if coll.gold_ids(q)]
    rng.shuffle(qids)
    groups, i = [], 0
    while i + n_facts <= len(qids) and len(groups) < n_items:
        g = qids[i:i + n_facts]
        i += n_facts
        golds = [coll.gold_ids(q) for q in g]
        if any(golds[a] & golds[b] for a in range(len(g)) for b in range(a + 1, len(g))):
            continue
        groups.append(g)
    return groups


def alloc_uniform(m: int, n: int) -> np.ndarray:
    base, rem = divmod(m, n)
    return np.asarray([base + (1 if i < rem else 0) for i in range(n)], dtype=int)


def alloc_proportional(weights: np.ndarray, m: int) -> np.ndarray:
    w = np.maximum(np.asarray(weights, dtype=float), 1e-6)
    a = np.maximum(1, np.round(w / w.sum() * m)).astype(int)
    while a.sum() > m:
        a[np.argmax(a)] -= 1
    while a.sum() < m:
        a[np.argmax(w / a)] += 1
    return a


def fill_aspects(lists, alloc, m, vecs, dedup: bool):
    """Take ``alloc[a]`` passages from each aspect list, optionally skipping
    near-duplicates of passages already in the pack."""
    picked, vec_rows = [], []
    for a, (idx, _) in enumerate(lists):
        ptr, taken = 0, 0
        while taken < alloc[a] and ptr < len(idx):
            j = int(idx[ptr])
            ptr += 1
            if dedup and vec_rows:
                sim = vecs[vec_rows] @ vecs[j].T
                if float(sim.max()) > DUP_THRESH:
                    continue
            picked.append(j)
            vec_rows.append(j)
            taken += 1
    # slack reclamation: spend unused slots on the next best passage of any aspect
    if len(picked) < m:
        ptrs = {a: 0 for a in range(len(lists))}
        for a, (idx, _) in enumerate(lists):
            ptrs[a] = min(alloc[a], len(idx))
        while len(picked) < m and any(ptrs[a] < len(lists[a][0]) for a in range(len(lists))):
            best, best_sc, best_a = -1, -1e9, -1
            for a, (idx, sc) in enumerate(lists):
                while ptrs[a] < len(idx):
                    j = int(idx[ptrs[a]])
                    ptrs[a] += 1
                    if j in picked:
                        continue
                    if dedup and vec_rows and float((vecs[vec_rows] @ vecs[j].T).max()) > DUP_THRESH:
                        continue
                    if sc[ptrs[a] - 1] > best_sc:
                        best, best_sc, best_a = j, float(sc[ptrs[a] - 1]), a
                    break
            if best < 0:
                break
            picked.append(best)
            vec_rows.append(best)
    return picked


def evaluate_group(coll, sub, g, m, method, lists, cat_idx, cat_sc, vecs, alloc_map,
                   reachable: int = 0, n_gold: int = 0):
    golds = [coll.gold_ids(q) for q in g]
    union = set().union(*golds)
    if method in ("concat", "concat_pack"):
        cand = cat_idx
        sc = cat_sc
        if method == "concat":
            picked = [int(i) for i in cand[:m]]
        else:
            sel = packing.select_aer(sc, vecs[cand], m, beta=0.35, tau=0.55, pool=30)
            picked = [int(i) for i in cand[sel]]
    else:
        if method == "uniform" or method == "uniform_dedup":
            alloc = alloc_uniform(m, len(g))
        elif method == "knee":
            alloc = alloc_proportional(np.asarray(alloc_map["knee"]), m)
        elif method == "oracle_alloc":
            alloc = alloc_proportional(np.asarray(alloc_map["oracle"]), m)
        else:
            raise ValueError(method)
        picked = fill_aspects(lists, alloc, m, vecs, dedup=(method == "uniform_dedup"))
    pids = [origin_id(sub.doc_ids[i]) for i in picked]
    pset = set(pids)
    n_hit = len(pset & union)
    er = n_hit / max(len(union), 1)
    er_norm = n_hit / reachable if reachable else 0.0
    acov = float(np.mean([1.0 if pset & gs else 0.0 for gs in golds]))
    red = 0.0
    if len(pids) > 1:
        rows = vecs[picked].toarray()
        red = metrics.mean_pairwise_cosine(rows)
    tok = float(sum(len(sub.doc_tokens[i]) for i in picked))
    return er, er_norm, acov, red, tok, len(pids)


def run(name: str, data_root: str, n_facts: int, seed: int = 0, retriever: str = "bm25") -> dict:
    coll = load_beir(data_root, name)
    groups = aspect_groups(coll, n_facts, seed=seed)
    sub_qids = sorted({q for g in groups for q in g})
    sub_queries = [coll.queries[q] for q in sub_qids]
    sub_pos = {q: i for i, q in enumerate(sub_qids)}
    cat_queries = [" ".join(coll.queries[q] for q in g) for g in groups]

    out = {"n_facts": n_facts, "n_requests": len(groups), "levels": {}}
    for dups in DUP_LEVELS:
        t0 = time.time()
        if dups == 0:
            sub = coll
        else:
            ids, toks = augment_bank(coll, dups)
            sub = Collection(name=coll.name, doc_ids=ids, doc_texts=[],
                             queries=coll.queries, qrels=coll.qrels)
            sub.tokens_docs = toks
        if retriever == "bm25":
            bm25 = BM25(sub.doc_tokens, k1=0.9, b=0.4)
            bm25.idf_lookup = {t: float(bm25.idf[j]) for t, j in bm25.vocab.token2id.items()}
        else:
            bm25 = TfidfCosine(sub.doc_tokens)
            bm25.idf_lookup = {t: float(bm25.idf[j]) for t, j in bm25.vocab.token2id.items()}
        vecs = TfidfCosine(sub.doc_tokens).doc_w
        sub_idx, sub_sc, _ = build_ranking(bm25, sub_queries)
        cat_idx, cat_sc, _ = build_ranking(bm25, cat_queries)

        # predicted per-aspect knee (cross-fitted over all single queries of the collection)
        feats = np.vstack([
            qpp.query_features(sub_sc[i], sub_queries[i], bm25.idf_lookup,
                               {t: 1.0 for t in bm25.vocab.token2id}, len(sub.doc_ids),
                               sub_idx[i][:5], [sub.doc_tokens[int(j)] for j in sub_idx[i][:5]])
            for i in range(len(sub_qids))
        ])
        targets = knee_targets(sub_idx, sub_qids, sub)
        pred = adaptive.fit_predict_cv(feats, targets, kind="hgb")
        pred_map = dict(zip(sub_qids, pred))

        entry = {"n_docs": len(sub.doc_ids)}
        methods = ["concat", "concat_pack", "uniform", "uniform_dedup", "knee", "oracle_alloc"]
        for m in BUDGETS:
            acc = {k: {"er": [], "er_norm": [], "acov": [], "red": [], "tok": [], "n": []}
                   for k in methods}
            for gi, g in enumerate(groups):
                lists = [(sub_idx[sub_pos[q]], sub_sc[sub_pos[q]]) for q in g]
                union_gold = set().union(*[coll.gold_ids(q) for q in g])
                pool = set()
                for idx, _ in lists:
                    pool.update(origin_id(sub.doc_ids[int(j)]) for j in idx)
                reachable = len(union_gold & pool)
                alloc_map = {
                    "knee": [max(pred_map[q], 1.0) for q in g],
                    "oracle": [len(coll.gold_ids(q)) for q in g],
                }
                for meth in methods:
                    er, er_norm, ac, red, tok, npick = evaluate_group(
                        coll, sub, g, m, meth, lists, cat_idx[gi], cat_sc[gi], vecs, alloc_map,
                        reachable=reachable, n_gold=len(union_gold))
                    acc[meth]["er"].append(er)
                    acc[meth]["er_norm"].append(er_norm)
                    acc[meth]["acov"].append(ac)
                    acc[meth]["red"].append(red)
                    acc[meth]["tok"].append(tok)
                    acc[meth]["n"].append(npick)
            for meth in methods:
                entry[f"{meth}-{m}"] = {
                    "er": float(np.mean(acc[meth]["er"])),
                    "er_norm": float(np.mean(acc[meth]["er_norm"])),
                    "aspect_cov": float(np.mean(acc[meth]["acov"])),
                    "redundancy": float(np.mean(acc[meth]["red"])),
                    "tokens": float(np.mean(acc[meth]["tok"])),
                    "n_passages": float(np.mean(acc[meth]["n"])),
                    "per_query_er": acc[meth]["er"],
                }
        entry["runtime_sec"] = round(time.time() - t0, 1)
        out["levels"][f"dups={dups}"] = entry
        print(f"  {name} A={n_facts} dups={dups} ({entry['runtime_sec']}s)", flush=True)
        del bm25, vecs, sub
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="results")
    ap.add_argument("--datasets", nargs="*", default=["scifact", "nfcorpus", "arguana", "scidocs", "fiqa"])
    ap.add_argument("--facts", type=int, nargs="+", default=[2, 3])
    ap.add_argument("--retriever", default="bm25", choices=["bm25", "tfidf"])
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    for name in args.datasets:
        if not os.path.isdir(os.path.join(args.data, name)):
            print(f"[miss] {name}")
            continue
        for nf in args.facts:
            suffix = "" if args.retriever == "bm25" else f"_{args.retriever}"
            path = os.path.join(args.out, f"dap{nf}_{name}{suffix}.json")
            if os.path.exists(path):
                print(f"[skip] {name} A={nf}")
                continue
            print(f"[run ] {name} A={nf}", flush=True)
            res = run(name, args.data, nf, retriever=args.retriever)
            with open(path, "w") as fh:
                json.dump(res, fh, indent=1)


if __name__ == "__main__":
    main()