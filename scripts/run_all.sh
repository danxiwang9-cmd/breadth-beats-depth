#!/usr/bin/env bash
# Reproduce every number in the paper. CPU only; ~40 min on 2 cores.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src"

python scripts/fetch_beir.py --out data scifact nfcorpus arguana scidocs fiqa

python -m aer.decomp --data data --out results --facts 2 3
python -m aer.decomp --retriever tfidf --data data --out results --datasets scifact nfcorpus arguana --facts 2
python -m aer.depth_matched --data data --out results
python -m aer.make_tables --results results --data data --tables paper/tables --figs paper/fig

cd paper
pdflatex -interaction=nonstopmode main && bibtex main
pdflatex -interaction=nonstopmode main && pdflatex -interaction=nonstopmode main
echo "done: paper/main.pdf"
