# Breadth Beats Depth — code and results

Code, data preparation and result files for the paper

> **Breadth Beats Depth: Budgeted Evidence Assembly for Memory-Augmented Agents**

The repository is fully self-contained: pure Python, CPU only, no model downloads and no
API keys. Every table and figure in the paper is regenerated from the JSON files in
`results/` by a single command.

## What the paper studies

An agent that answers from an external memory has a fixed number of passage slots `m` in its
prompt. The default recipe is to search *deep*: embed the whole request as one query, rank the
memory bank, take the top-`m`. This repository measures the alternative — spend the same
budget *wide*, across the aspects of the request — and studies the assembly problem it
creates.

* `concat` — concatenate the aspect queries, take top-`m` (baseline used by most frameworks)
* `concat+pack` — the same ranking, re-selected by a single-list submodular packer
* `DAP (uniform)` — decompose, split the budget evenly across aspects, fill each aspect list
* `DAP (dedup)` — as above, but skip candidates that near-duplicate a passage already packed
* `DAP (knee)` — allocation proportional to a predicted per-aspect knee depth
* `DAP (oracle alloc.)` — allocation by the true number of relevant passages (analysis bound)

Metrics: evidence recall (ER), aspect coverage (ACov), within-pack redundancy, tokens.

## Quick start

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt

# 1) fetch the five BEIR collections (~180 MB, parallel range download)
python scripts/fetch_beir.py --out data scifact nfcorpus arguana scidocs fiqa

# 2) run the experiments (CPU only; ~25 min on 2 cores)
python -m aer.decomp --data data --out results --facts 2 3
python -m aer.decomp --retriever tfidf --data data --out results --facts 2
python -m aer.depth_matched --data data --out results

# 3) optional: threshold sensitivity and the per-collection second retriever
python -m aer.dedup_threshold --data data --out results scifact nfcorpus arguana scidocs
python -m aer.depth_matched --data data --out results --datasets scidocs fiqa

# 4) regenerate every table and figure in the paper
python -m aer.make_tables --results results --data data --tables paper/tables --figs paper/fig

# 5) rebuild the paper
cd paper && pdflatex main && bibtex main && pdflatex main && pdflatex main
```

`PYTHONPATH` must contain `src/`; either `cd src` before invoking `python -m aer...`, or
`export PYTHONPATH=$PWD/src`.

## Repository layout

```
src/aer/
  data.py             BEIR loading, tokenization, duplicate-id mapping, bootstrap tests
  retrieval.py        sparse BM25 and sublinear TF-IDF cosine rankers (scipy)
  decomp.py           multi-aspect request construction + all assembly methods (DAP)
  dedup_threshold.py  sensitivity of dedup-aware filling to the similarity threshold
  packing.py          single-list selectors (top-m, threshold, MMR, aspect-coverage, ...)
  tokenpack.py        token-budgeted filling variants
  qpp.py              label-free query features (score shape, clarity, specificity)
  adaptive.py         knee target, cross-fitted depth regression
  depth_matched.py    depth-saturation analysis and knee-prediction quality
  run_experiments.py  single-aspect pipelines (depth policies, packing, stress test)
  make_tables.py      LaTeX tables + figures from results/*.json
scripts/
  fetch_beir.py       chunked multi-connection downloader for the BEIR zips
  build_bib.py        citation audit against OpenAlex + main.bib generation
  probe_decomp.py     scratch probe: decomposition vs concatenation
  tune_packer.py      scratch probe: packer hyper-parameters on composite queries
results/              raw per-request JSON (all numbers in the paper)
paper/                CVPR 2026 author kit, sections, generated tables, figures, PDF
docs/aris_pipeline.md how the study was produced with the ARIS workflow
```

## Data

Five public BEIR collections are downloaded with `scripts/fetch_beir.py`:

| collection | #entries | #queries | note |
|---|---|---|---|
| SciFact | 5,183 | 300 | scientific claim verification |
| NFCorpus | 3,633 | 323 | biomedical retrieval |
| ArguAna | 8,674 | 1,406 | argument retrieval, very redundant |
| SCIDOCS | 25,657 | 1,000 | citation prediction |
| FiQA | 57,638 | 648 | financial question answering |

Multi-aspect requests are constructed from real queries with pairwise disjoint relevant sets,
300 per collection, fixed seed. Two redundancy levels are evaluated: `c=0` (curated bank) and
`c=3` (three near-duplicate copies per entry, 12 % token dropout, fixed seed). Copies are
retrievable and count as evidence for the entry they copy; all metrics are computed on
original identifiers.

## Headline numbers (macro-averaged, two-aspect requests)

| setting | concatenated top-`m` | DAP (dedup) |
|---|---|---|
| `c=0`, `m=3` | 0.223 | 0.250 (+12 %) |
| `c=3`, `m=3` | 0.144 | 0.287 (+99 %) |
| `c=3`, `m=5` | 0.204 | 0.382 (+87 %) |

Normalised evidence recall (reachable-set normalised) over SciFact / NFCorpus / ArguAna /
SCIDOCS / FiQA. On a four-times redundant bank the dedup-aware assembler reproduces curated
recall to within 0.002 on every collection (Table 2 of the paper). Depth is flat from `k=5` to
`k=100` on all five collections and drops on ArguAna (0.432 → 0.336); allocation policy is
within 0.002 ER of an oracle; per-query knee prediction has `R² ≤ −0.01`.

## Reproducibility notes

* No stochastic training: the only randomness is request sampling and duplicate dropout, both
  seeded (`seed=0`).
* The knee predictor is always evaluated with 5-fold cross-fitting, so no query is scored by a
  model that saw it.
* Results are stored per request (`per_query_er`), so paired tests can be recomputed without
  re-running the pipeline.

## Citation

If you use this code, please cite the paper in `paper/main.pdf`.