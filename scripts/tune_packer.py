"""Ad-hoc hyper-parameter sweep for the aspect packer on composite queries."""
import itertools
import sys

import numpy as np

sys.path.insert(0, "src")
from aer import multifact, metrics, packing  # noqa: E402
from aer.data import load_beir  # noqa: E402
from aer.retrieval import BM25, TfidfCosine  # noqa: E402
from aer.run_experiments import build_ranking  # noqa: E402

name = sys.argv[1] if len(sys.argv) > 1 else "scifact"
nf = int(sys.argv[2]) if len(sys.argv) > 2 else 2
coll = load_beir("data", name)
groups = multifact.make_composite(coll, n_facts=nf, n_items=200)
queries = [" ".join(coll.queries[q] for q in g) for g in groups]
bm25 = BM25(coll.doc_tokens, k1=0.9, b=0.4)
top_idx, top_sc, _ = build_ranking(bm25, queries)
vecs = TfidfCosine(coll.doc_tokens).doc_w

print(f"{name} facts={nf} items={len(groups)}")
for m in (2, 3, 4):
    for pool, beta in itertools.product((10, 20, 30, 50), (0.2, 0.35, 0.5)):
        ers, acs, reds = [], [], []
        for gi, g in enumerate(groups):
            golds = [coll.gold_ids(q) for q in g]
            union = set().union(*golds)
            cand, sc = top_idx[gi], top_sc[gi]
            sel = packing.select_aer(sc, vecs[cand], m, beta=beta, tau=0.55, pool=pool)
            pset = {coll.doc_ids[int(i)] for i in cand[sel]}
            ers.append(len(pset & union) / max(len(union), 1))
            acs.append(np.mean([1.0 if pset & gs else 0.0 for gs in golds]))
            reds.append(metrics.mean_pairwise_cosine(vecs[cand[sel]].toarray()))
        print(f"  m={m} pool={pool:3d} beta={beta:.2f} ER={np.mean(ers):.3f} ACov={np.mean(acs):.3f} Red={np.mean(reds):.3f}")
    # baselines
    for meth, kw in [("topm", {}), ("mmr", {"lam": 0.7}), ("mmr", {"lam": 0.5})]:
        ers, acs = [], []
        for gi, g in enumerate(groups):
            golds = [coll.gold_ids(q) for q in g]
            union = set().union(*golds)
            cand, sc = top_idx[gi], top_sc[gi]
            sel = packing.SELECTORS[meth](sc, vecs[cand], m, **kw)
            pset = {coll.doc_ids[int(i)] for i in cand[sel]}
            ers.append(len(pset & union) / max(len(union), 1))
            acs.append(np.mean([1.0 if pset & gs else 0.0 for gs in golds]))
        print(f"  m={m} {meth}{kw} ER={np.mean(ers):.3f} ACov={np.mean(acs):.3f}")