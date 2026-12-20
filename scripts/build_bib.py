#!/usr/bin/env python3
"""Citation audit + BibTeX generation.

Every reference used in the paper is looked up in OpenAlex; the record is accepted
only if the returned title is close to the requested one. The script then writes
`main.bib` from the verified metadata, so no bibliography entry is invented.

Usage: python scripts/build_bib.py --out paper/main.bib
"""
from __future__ import annotations

import argparse
import difflib
import json
import re
import time
import urllib.parse
import urllib.request

REFS = {
    "lewis2020rag": "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks",
    "karpukhin2020dpr": "Dense Passage Retrieval for Open-Domain Question Answering",
    "thakur2021beir": "BEIR: A Heterogeneous Benchmark for Zero-shot Evaluation of Information Retrieval Models",
    "carbonell1998mmr": "The Use of MMR, Diversity-Based Reranking for Reordering Documents and Producing Summaries",
    "kulesza2012dpp": "Determinantal Point Processes for Machine Learning",
    "lin2011submodular": "A Class of Submodular Functions for Document Summarization",
    "nemhauser1978analysis": "An analysis of approximations for maximizing submodular set functions",
    "cronentownsend2002predicting": "Predicting query performance",
    "zhou2007query": "Query performance prediction in web search environments",
    "jeong2024adaptiverag": "Adaptive-RAG: Learning to Adapt Retrieval-Augmented Large Language Models through Question Complexity",
    "asai2024selfrag": "Self-RAG: Learning to Retrieve, Generate, and Critique through Self-Reflection",
    "jiang2023flare": "Active Retrieval Augmented Generation",
    "trivedi2023ircot": "Interleaving Retrieval with Chain-of-Thought Reasoning for Knowledge-Intensive Multi-Step Questions",
    "packer2023memgpt": "MemGPT: Towards LLMs as Operating Systems",
    "park2023generative": "Generative Agents: Interactive Simulacra of Human Behavior",
    "zhong2024memorybank": "MemoryBank: Enhancing Large Language Models with Long-Term Memory",
    "maharana2024locomo": "Evaluating Very Long-Term Conversational Memory of LLM Agents",
    "xu2024recomp": "RECOMP: Improving Retrieval-Augmented LMs with Compression and Selective Augmentation",
    "liu2024lost": "Lost in the Middle: How Language Models Use Long Contexts",
    "shi2023distracted": "Large Language Models Can Be Easily Distracted by Irrelevant Context",
    "khattab2020colbert": "ColBERT: Efficient and Effective Passage Search via Contextualized Late Interaction over BERT",
    "formal2021splade": "SPLADE: Sparse Lexical and Expansion Model for First Stage Ranking",
    "jiang2023llmlingua": "LLMLingua: Compressing Prompts for Accelerated Inference of Large Language Models",
    "press2023selfask": "Measuring and Narrowing the Compositionality Gap in Language Models",
    "zhou2023leasttomost": "Least-to-Most Prompting Enables Complex Reasoning in Large Language Models",
    "robertson2009bm25": "The Probabilistic Relevance Framework: BM25 and Beyond",
}

SHORT_VENUE = {
    "neurips": "Advances in Neural Information Processing Systems (NeurIPS)",
    "neural information processing systems": "Advances in Neural Information Processing Systems (NeurIPS)",
    "emnlp": "Proceedings of EMNLP",
    "conference on empirical methods in natural language processing": "Proceedings of EMNLP",
    "acl": "Proceedings of ACL",
    "annual meeting of the association for computational linguistics": "Proceedings of ACL",
    "naacl": "Proceedings of NAACL-HLT",
    "iclr": "International Conference on Learning Representations (ICLR)",
    "international conference on learning representations": "International Conference on Learning Representations (ICLR)",
    "icml": "Proceedings of ICML",
    "international conference on machine learning": "Proceedings of ICML",
    "sigir": "Proceedings of SIGIR",
    "international acm sigir conference": "Proceedings of SIGIR",
    "uist": "Proceedings of UIST",
    "tacl": "Transactions of the ACL (TACL)",
    "transactions of the association for computational linguistics": "Transactions of the ACL (TACL)",
    "foundations and trends": "Foundations and Trends in Machine Learning",
    "mathematical programming": "Mathematical Programming",
    "eacl": "Proceedings of EACL",
    "conference of the european chapter": "Proceedings of EACL",
}


def norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()


def query(title: str, rows: int = 5) -> list[dict]:
    url = ("https://api.openalex.org/works?search="
           + urllib.parse.quote(title)
           + f"&per-page={rows}&select=title,publication_year,primary_location,authorships,doi,type")
    for attempt in range(5):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "aris-pipeline/1.0 (mailto:a@b.c)"})
            with urllib.request.urlopen(req, timeout=45) as r:
                return json.load(r).get("results", [])
        except Exception as exc:
            print(f"   ! {exc}")
            time.sleep(2 + attempt * 2)
    return []


def pick(title: str, cands: list[dict]):
    best, best_s = None, 0.0
    for c in cands:
        s = difflib.SequenceMatcher(None, norm(title), norm(c.get("title") or "")).ratio()
        if s > best_s:
            best, best_s = c, s
    return (best, best_s) if best_s >= 0.82 else (None, best_s)


def venue_of(rec: dict) -> str:
    src = ((rec.get("primary_location") or {}).get("source") or {})
    return src.get("display_name") or ""


def short_venue(v: str) -> str:
    low = v.lower()
    for k, short in SHORT_VENUE.items():
        if k in low:
            return short
    return v


def to_bib(key: str, rec: dict, title: str) -> str:
    authors = [a["author"]["display_name"] for a in rec.get("authorships", [])]
    if len(authors) > 6:
        authors = authors[:6] + ["others"]
    auth = " and ".join(authors) if authors else "Anonymous"
    year = rec.get("publication_year") or ""
    venue = short_venue(venue_of(rec))
    t = (rec.get("title") or title).replace("&", r"\&")
    doi = (rec.get("doi") or "").replace("https://doi.org/", "")
    kind = "article" if rec.get("type") == "article" and venue else "inproceedings"
    fields = [f"  author    = {{{auth}}}", f"  title     = {{{{{t}}}}}"]
    if kind == "article":
        fields.append(f"  journal   = {{{venue or 'arXiv preprint'}}}")
    else:
        fields.append(f"  booktitle = {{{venue or 'arXiv preprint'}}}")
    fields.append(f"  year      = {{{year}}}")
    if doi:
        fields.append(f"  doi       = {{{doi}}}")
    return f"@{kind}{{{key},\n" + ",\n".join(fields) + "\n}\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="paper/main.bib")
    ap.add_argument("--audit", default="results/citation_audit.json")
    args = ap.parse_args()
    entries, audit, missing = [], {}, []
    for key, title in REFS.items():
        rec, score = pick(title, query(title))
        if rec is None:
            print(f"[MISS] {key} ({score:.2f}) {title}")
            missing.append(key)
            continue
        audit[key] = {"requested": title, "matched": rec.get("title"),
                      "year": rec.get("publication_year"), "venue": venue_of(rec),
                      "doi": rec.get("doi"), "score": round(score, 3)}
        print(f"[ok  ] {key} ({score:.2f}) {rec.get('publication_year')} | {venue_of(rec)[:60]}")
        entries.append(to_bib(key, rec, title))
        time.sleep(0.4)
    with open(args.out, "w") as fh:
        fh.write("\n".join(entries))
    with open(args.audit, "w") as fh:
        json.dump(audit, fh, indent=1)
    print(f"wrote {len(entries)} entries -> {args.out}; missing: {missing}")


if __name__ == "__main__":
    main()