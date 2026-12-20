#!/usr/bin/env python3
"""Citation audit: resolve every reference title against DBLP.

This mirrors the ``/citation-audit`` stage of the ARIS pipeline: instead of
trusting model-generated BibTeX, each entry is looked up in DBLP and the returned
title / venue / year / authors are printed for manual confirmation before the
.bib file is written.

Usage: python scripts/verify_refs.py
"""
from __future__ import annotations

import json
import time
import urllib.parse
import urllib.request

TITLES = [
    "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks",
    "Dense Passage Retrieval for Open-Domain Question Answering",
    "Leveraging Passage Retrieval with Generative Models for Open Domain Question Answering",
    "BEIR: A Heterogeneous Benchmark for Zero-shot Evaluation of Information Retrieval Models",
    "The Use of MMR, Diversity-Based Reranking for Reordering Documents and Producing Summaries",
    "Determinantal Point Processes for Machine Learning",
    "A Class of Submodular Functions for Document Summarization",
    "An analysis of approximations for maximizing submodular set functions",
    "Predicting query performance",
    "Query performance prediction in web search environments",
    "Adaptive-RAG: Learning to Adapt Retrieval-Augmented Large Language Models through Question Complexity",
    "Self-RAG: Learning to Retrieve, Generate, and Critique through Self-Reflection",
    "Active Retrieval Augmented Generation",
    "Interleaving Retrieval with Chain-of-Thought Reasoning for Knowledge-Intensive Multi-Step Questions",
    "MemGPT: Towards LLMs as Operating Systems",
    "Generative Agents: Interactive Simulacra of Human Behavior",
    "MemoryBank: Enhancing Large Language Models with Long-Term Memory",
    "Evaluating Very Long-Term Conversational Memory of LLM Agents",
    "RECOMP: Improving Retrieval-Augmented LMs with Compression and Selective Augmentation",
    "Lost in the Middle: How Language Models Use Long Contexts",
    "Large Language Models Can Be Easily Distracted by Irrelevant Context",
    "ColBERT: Efficient and Effective Passage Search via Contextualized Late Interaction over BERT",
    "SPLADE: Sparse Lexical and Expansion Model for First Stage Ranking",
    "LLMLingua: Compressing Prompts for Accelerated Inference of Large Language Models",
    "Okapi at TREC-3",
]


def lookup(title: str, hits: int = 3) -> list[dict]:
    q = urllib.parse.quote(title)
    url = f"https://dblp.org/search/publ/api?q={q}&format=json&h={hits}"
    for attempt in range(4):
        try:
            with urllib.request.urlopen(url, timeout=45) as r:
                data = json.load(r)
            out = []
            for hit in data.get("result", {}).get("hits", {}).get("hit", []):
                info = hit["info"]
                authors = info.get("authors", {}).get("author", [])
                if isinstance(authors, dict):
                    authors = [authors]
                out.append({
                    "title": info.get("title"),
                    "venue": info.get("venue"),
                    "year": info.get("year"),
                    "type": info.get("type"),
                    "doi": info.get("doi"),
                    "authors": [a["text"] for a in authors][:8],
                })
            return out
        except Exception as exc:  # network hiccup -> back off and retry
            print(f"   ! {exc}; retrying")
            time.sleep(3 + 2 * attempt)
    return []


def main() -> None:
    for i, t in enumerate(TITLES, 1):
        print(f"[{i:2d}] {t}")
        for hit in lookup(t):
            print(f"     - {hit['year']} | {hit['venue']} | {hit['type']}")
            print(f"       {hit['title']}")
            print(f"       {', '.join(hit['authors'])}")
        time.sleep(1)


if __name__ == "__main__":
    main()