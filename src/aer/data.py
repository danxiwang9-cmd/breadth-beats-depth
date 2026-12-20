"""Dataset loading utilities for BEIR-style collections."""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field

import numpy as np

TOKEN_RE = re.compile(r"[a-z0-9]+")
DUP_RE = re.compile(r"#dup\d+$")


def origin_id(doc_id: str) -> str:
    """Map an injected near-duplicate back to the memory entry it copies."""
    return DUP_RE.sub("", doc_id)


def tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokenizer (no stemming, model-free)."""
    return TOKEN_RE.findall(text.lower())


@dataclass
class Collection:
    """A BEIR collection with the standard ``test`` qrels split."""

    name: str
    doc_ids: list[str]
    doc_texts: list[str]
    queries: dict[str, str]
    qrels: dict[str, dict[str, int]]
    tokens_docs: list[list[str]] = field(default_factory=list)
    train_qrels: dict[str, dict[str, int]] = field(default_factory=dict)
    train_queries: dict[str, str] = field(default_factory=dict)

    @property
    def doc_tokens(self) -> list[list[str]]:
        if not self.tokens_docs:
            self.tokens_docs = [tokenize(t) for t in self.doc_texts]
        return self.tokens_docs

    def gold_ids(self, qid: str) -> set[str]:
        return {d for d, r in self.qrels.get(qid, {}).items() if r > 0}


def _read_qrels(path: str) -> dict[str, dict[str, int]]:
    out: dict[str, dict[str, int]] = {}
    if not os.path.exists(path):
        return out
    with open(path) as fh:
        for line in fh:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 3 or parts[0] == "query-id":
                continue
            qid, did, rel = parts[0], parts[1], int(float(parts[2]))
            if rel <= 0:
                continue
            out.setdefault(qid, {})[did] = rel
    return out


def load_beir(root: str, name: str) -> Collection:
    base = os.path.join(root, name)
    doc_ids, doc_texts = [], []
    with open(os.path.join(base, "corpus.jsonl")) as fh:
        for line in fh:
            rec = json.loads(line)
            title = (rec.get("title") or "").strip()
            text = (rec.get("text") or "").strip()
            doc_ids.append(str(rec["_id"]))
            doc_texts.append((title + " " + text).strip())
    queries = {}
    with open(os.path.join(base, "queries.jsonl")) as fh:
        for line in fh:
            rec = json.loads(line)
            queries[str(rec["_id"])] = (rec.get("title") or "") + " " + rec.get("text", "")
    qrels = _read_qrels(os.path.join(base, "qrels", "test.tsv"))
    # keep only queries that have at least one judged positive document
    qrels = {q: v for q, v in qrels.items() if q in queries and v}
    train_qrels = _read_qrels(os.path.join(base, "qrels", "train.tsv"))
    train_qrels = {q: v for q, v in train_qrels.items() if q in queries}
    return Collection(
        name=name,
        doc_ids=doc_ids,
        doc_texts=doc_texts,
        queries={q: queries[q] for q in qrels},
        qrels=qrels,
        train_qrels=train_qrels,
        train_queries={q: queries[q] for q in train_qrels},
    )


def bootstrap_ci(values: np.ndarray, n_boot: int = 2000, seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(values), size=(n_boot, len(values)))
    means = values[idx].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def paired_bootstrap_p(a: np.ndarray, b: np.ndarray, n_boot: int = 5000, seed: int = 0) -> float:
    """Two-sided paired bootstrap test on the mean difference a - b."""
    rng = np.random.default_rng(seed)
    diff = a - b
    obs = diff.mean()
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    means = diff[idx].mean(axis=1)
    # centred null distribution
    null = means - obs
    p = float((np.abs(null) >= abs(obs)).mean())
    return p