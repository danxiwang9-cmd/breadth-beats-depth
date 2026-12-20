"""Sparse lexical retrievers (BM25 and TF-IDF cosine) built on scipy.sparse."""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from .data import tokenize


def _topk(Q: sp.csr_matrix, doc_w: sp.csr_matrix, depth: int, chunk: int = 8):
    """Streaming top-``depth`` retrieval that never materialises the full score matrix."""
    n = Q.shape[0]
    depth = min(depth, doc_w.shape[0])
    idx_out = np.zeros((n, depth), dtype=np.int32)
    sc_out = np.zeros((n, depth), dtype=np.float32)
    for start in range(0, n, chunk):
        stop = min(start + chunk, n)
        S = np.asarray((Q[start:stop] @ doc_w.T).todense(), dtype=np.float32)
        part = np.argpartition(-S, depth - 1, axis=1)[:, :depth]
        rows = np.arange(stop - start)[:, None]
        vals = S[rows, part]
        order = np.argsort(-vals, axis=1)
        idx_out[start:stop] = part[rows, order]
        sc_out[start:stop] = vals[rows, order]
    return idx_out, sc_out


class Vocab:
    def __init__(self, docs_tokens: list[list[str]]):
        vocab: dict[str, int] = {}
        for toks in docs_tokens:
            for t in toks:
                if t not in vocab:
                    vocab[t] = len(vocab)
        self.token2id = vocab
        self.size = len(vocab)

    def transform(self, texts: list[list[str]]) -> sp.csr_matrix:
        indptr = [0]
        indices: list[int] = []
        data: list[float] = []
        for toks in texts:
            counts: dict[int, int] = {}
            for t in toks:
                j = self.token2id.get(t)
                if j is not None:
                    counts[j] = counts.get(j, 0) + 1
            for j in sorted(counts):
                indices.append(j)
                data.append(float(counts[j]))
            indptr.append(len(indices))
        return sp.csr_matrix(
            (np.asarray(data, dtype=np.float32), np.asarray(indices, dtype=np.int32), np.asarray(indptr, dtype=np.int32)),
            shape=(len(texts), self.size),
        )


class BM25:
    """Okapi BM25 with k1/b tuning, vectorised over queries in chunks."""

    def __init__(self, docs_tokens: list[list[str]], k1: float = 0.9, b: float = 0.4):
        self.vocab = Vocab(docs_tokens)
        tf = self.vocab.transform(docs_tokens).tocsr()
        self.n_docs = tf.shape[0]
        self.k1, self.b = k1, b
        dl = np.asarray(tf.sum(axis=1)).ravel()
        avgdl = max(dl.mean(), 1e-6)
        df = np.asarray((tf > 0).sum(axis=0)).ravel()
        self.idf = np.log(1.0 + (self.n_docs - df + 0.5) / (df + 0.5)).astype(np.float32)
        # document-side saturation factor, computed on the sparse payload only
        counts = tf.data.astype(np.float32)
        dl_per_nnz = np.repeat(dl.astype(np.float32), np.diff(tf.indptr))
        denom = counts + k1 * (1.0 - b + b * dl_per_nnz / avgdl)
        weights = counts * (k1 + 1.0) / denom
        weights = weights * self.idf[tf.indices]
        self.doc_w = sp.csr_matrix((weights.astype(np.float32), tf.indices, tf.indptr), shape=tf.shape)
        self.doc_len = dl

    def score(self, queries: list[str], chunk: int = 32) -> np.ndarray:
        qtok = [tokenize(q) for q in queries]
        Q = self.vocab.transform(qtok).tocsr()
        out = np.zeros((len(queries), self.n_docs), dtype=np.float32)
        for start in range(0, len(queries), chunk):
            stop = min(start + chunk, len(queries))
            out[start:stop] = (Q[start:stop] @ self.doc_w.T).toarray()
        return out

    def topk(self, queries: list[str], depth: int, chunk: int = 8):
        Q = self._weight(self.vocab.transform([tokenize(q) for q in queries]).tocsr())
        return _topk(Q, self.doc_w, depth, chunk)

    def topk(self, queries: list[str], depth: int, chunk: int = 8):
        Q = self.vocab.transform([tokenize(q) for q in queries]).tocsr()
        return _topk(Q, self.doc_w, depth, chunk)

    def query_term_idf(self, query: str) -> float:
        toks = [self.vocab.token2id[t] for t in tokenize(query) if t in self.vocab.token2id]
        return float(np.mean(self.idf[toks])) if toks else 0.0


class TfidfCosine:
    """Sublinear TF-IDF cosine similarity retriever (a second, independent ranker)."""

    def __init__(self, docs_tokens: list[list[str]]):
        self.vocab = Vocab(docs_tokens)
        tf = self.vocab.transform(docs_tokens).tocsr()
        df = np.asarray((tf > 0).sum(axis=0)).ravel()
        self.idf = np.log((1.0 + tf.shape[0]) / (1.0 + df)) + 1.0
        self.doc_w = self._weight(tf)
        self.n_docs = tf.shape[0]

    def _weight(self, tf: sp.csr_matrix) -> sp.csr_matrix:
        data = np.log1p(tf.data) * self.idf[tf.indices]
        m = sp.csr_matrix((data, tf.indices, tf.indptr), shape=tf.shape)
        norms = np.sqrt(np.asarray(m.multiply(m).sum(axis=1)).ravel())
        norms[norms == 0] = 1.0
        return sp.diags(1.0 / norms) @ m

    def score(self, queries: list[str], chunk: int = 32) -> np.ndarray:
        qtok = [tokenize(q) for q in queries]
        Q = self._weight(self.vocab.transform(qtok).tocsr())
        out = np.zeros((len(queries), self.n_docs), dtype=np.float32)
        for start in range(0, len(queries), chunk):
            stop = min(start + chunk, len(queries))
            out[start:stop] = (Q[start:stop] @ self.doc_w.T).toarray()
        return out

    def topk(self, queries: list[str], depth: int, chunk: int = 8):
        Q = self._weight(self.vocab.transform([tokenize(q) for q in queries]).tocsr())
        return _topk(Q, self.doc_w, depth, chunk)