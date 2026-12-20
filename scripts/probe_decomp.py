"""Probe: does per-aspect budget allocation beat concatenated top-m?"""
import sys

import numpy as np

sys.path.insert(0, "src")
from aer import adaptive, multifact, packing, qpp  # noqa: E402
from aer.data import load_beir  # noqa: E402
from aer.retrieval import BM25, TfidfCosine  # noqa: E402
from aer.run_experiments import build_ranking, knee_targets  # noqa: E402

name = sys.argv[1] if len(sys.argv) > 1 else "scifact"
nf = int(sys.argv[2]) if len(sys.argv) > 2 else 2
top_k = 100

coll = load_beir("data", name)
groups = multifact.make_composite(coll, n_facts=nf, n_items=300)
bm25 = BM25(coll.doc_tokens, k1=0.9, b=0.4)
bm25.idf_lookup = {t: float(bm25.idf[j]) for t, j in bm25.vocab.token2id.items()}
vecs = TfidfCosine(coll.doc_tokens).doc_w

# sub-query rankings (per aspect) and a global per-query feature/knee model
sub_qids = sorted({q for g in groups for q in g})
sub_rank_idx, sub_rank_sc, _ = build_ranking(bm25, [coll.queries[q] for q in sub_qids])
sub_pos = {q: i for i, q in enumerate(sub_qids)}
sub_feats = None
sub_knee = knee_targets(sub_rank_idx, sub_qids, coll)
# concatenated ranking for the composite query
concat_queries = [" ".join(coll.queries[q] for q in g) for g in groups]
cat_idx, cat_sc, _ = build_ranking(bm25, concat_queries)


def scores_at(qid):
    i = sub_pos[qid]
    return sub_rank_idx[i], sub_rank_sc[i]


for m in (3, 4, 5, 6):
    res = {}
    # (a) concatenated top-m
    for tag in ("concat_top",):
        er, ac = [], []
        for gi, g in enumerate(groups):
            golds = [coll.gold_ids(q) for q in g]
            union = set().union(*golds)
            sel = list(range(m))
            pids = {coll.doc_ids[int(i)] for i in cat_idx[gi, sel]}
            er.append(len(pids & union) / len(union))
            ac.append(np.mean([1.0 if pids & gs else 0.0 for gs in golds]))
        res[tag] = (np.mean(er), np.mean(ac))
    # (b) uniform allocation
    allocs = {}
    for gi, g in enumerate(groups):
        base = m // len(g)
        rem = m - base * len(g)
        a = [base + (1 if i < rem else 0) for i in range(len(g))]
        allocs[(gi, "uniform")] = a
    for tag, alloc_fn in (("decomp_uniform", lambda gi, g: allocs[(gi, "uniform")]),):
        er, ac = [], []
        for gi, g in enumerate(groups):
            golds = [coll.gold_ids(q) for q in g]
            union = set().union(*golds)
            picks = []
            for q, na in zip(g, alloc_fn(gi, g)):
                if na <= 0:
                    continue
                idx, sc = scores_at(q)
                picks += [int(x) for x in idx[:na]]
            pids = {coll.doc_ids[i] for i in picks}
            er.append(len(pids & union) / len(union))
            ac.append(np.mean([1.0 if pids & gs else 0.0 for gs in golds]))
        res[tag] = (np.mean(er), np.mean(ac))
    # (c) knee-proportional allocation using predicted knees (CV on sub-queries)
    pred = adaptive.fit_predict_cv(
        np.vstack([qpp.query_features(sub_rank_sc[sub_pos[q]],
                                      coll.queries[q], bm25.idf_lookup,
                                      {t: 1.0 for t in bm25.vocab.token2id}, len(coll.doc_ids),
                                      sub_rank_idx[sub_pos[q]][:5],
                                      [coll.doc_tokens[int(i)] for i in sub_rank_idx[sub_pos[q]][:5]])
                  for q in sub_qids]),
        sub_knee, kind="hgb")
    pred_map = dict(zip(sub_qids, pred))
    er, ac = [], []
    for gi, g in enumerate(groups):
        golds = [coll.gold_ids(q) for q in g]
        union = set().union(*golds)
        w = np.array([max(pred_map[q], 1.0) for q in g])
        alloc = np.maximum(1, np.round(w / w.sum() * m)).astype(int)
        while alloc.sum() > m:
            alloc[np.argmax(alloc)] -= 1
        while alloc.sum() < m:
            alloc[np.argmax(w / alloc)] += 1
        picks = []
        for q, na in zip(g, alloc):
            idx, sc = scores_at(q)
            picks += [int(x) for x in idx[:na]]
        pids = {coll.doc_ids[i] for i in picks}
        er.append(len(pids & union) / len(union))
        ac.append(np.mean([1.0 if pids & gs else 0.0 for gs in golds]))
    res["decomp_knee"] = (np.mean(er), np.mean(ac))
    # (d) oracle allocation: proportional to number of gold docs (upper bound for allocation)
    er, ac = [], []
    for gi, g in enumerate(groups):
        golds = [coll.gold_ids(q) for q in g]
        union = set().union(*golds)
        w = np.array([len(gs) for gs in golds], dtype=float)
        alloc = np.maximum(1, np.round(w / w.sum() * m)).astype(int)
        while alloc.sum() > m:
            alloc[np.argmax(alloc)] -= 1
        picks = []
        for q, na in zip(g, alloc):
            idx, sc = scores_at(q)
            picks += [int(x) for x in idx[:na]]
        pids = {coll.doc_ids[i] for i in picks}
        er.append(len(pids & union) / len(union))
        ac.append(np.mean([1.0 if pids & gs else 0.0 for gs in golds]))
    res["oracle_alloc"] = (np.mean(er), np.mean(ac))
    print(f"{name} facts={nf} m={m}: " + "  ".join(f"{k}={v[0]:.3f}/{v[1]:.3f}" for k, v in res.items()), flush=True)