"""Formula similarity.

Ingredient labels are listed from highest to lowest concentration (down to
about 1%, after which order is free). So two products that share the first
five ingredients in the same order are much more alike than two that share
the same 30 names in a scrambled order. The main score here weights each
ingredient by where it sits on the label and by how rare it is, then takes a
weighted Jaccard (Ruzicka) similarity:

    sim(A, B) = sum_i min(wA_i, wB_i) / sum_i max(wA_i, wB_i)

with w_i = position_weight(rank of i) * idf(i). It is 1.0 for identical lists
and 0.0 when nothing is shared. Two order-blind baselines are kept for
comparison: plain Jaccard on the ingredient sets, and TF-IDF cosine.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.metrics import pairwise_distances


def build_vocab(lists) -> dict[str, int]:
    vocab: dict[str, int] = {}
    for lst in lists:
        for n in lst:
            if n not in vocab:
                vocab[n] = len(vocab)
    return vocab


def idf_weights(lists, vocab) -> np.ndarray:
    n_docs = len(lists)
    df = np.zeros(len(vocab))
    for lst in lists:
        for n in set(lst):
            df[vocab[n]] += 1
    # Smooth idf, as in scikit-learn: never zero, so water still counts a little.
    return np.log((1 + n_docs) / (1 + df)) + 1


def position_weight(rank: np.ndarray, alpha: float) -> np.ndarray:
    """rank is 1-based. alpha=0 ignores order; larger alpha trusts the top of the label more."""
    return 1.0 / np.power(rank, alpha)


def weight_matrix(lists, vocab, idf, alpha: float = 0.5, use_idf: bool = True) -> sparse.csr_matrix:
    rows, cols, vals = [], [], []
    for i, lst in enumerate(lists):
        if not lst:
            continue
        ranks = np.arange(1, len(lst) + 1, dtype=float)
        w = position_weight(ranks, alpha)
        for n, wi in zip(lst, w):
            j = vocab.get(n)
            if j is None:
                continue
            rows.append(i)
            cols.append(j)
            vals.append(wi * (idf[j] if use_idf else 1.0))
    return sparse.csr_matrix((vals, (rows, cols)), shape=(len(lists), len(vocab)))


def ruzicka(X: sparse.csr_matrix, Y: sparse.csr_matrix | None = None) -> np.ndarray:
    """Weighted Jaccard between rows, using sum(min) = (|a|+|b|-|a-b|)/2."""
    Y = X if Y is None else Y
    l1 = pairwise_distances(X, Y, metric="manhattan")
    sx = np.asarray(X.sum(axis=1)).ravel()[:, None]
    sy = np.asarray(Y.sum(axis=1)).ravel()[None, :]
    smin = (sx + sy - l1) / 2
    smax = (sx + sy + l1) / 2
    with np.errstate(invalid="ignore", divide="ignore"):
        sim = np.where(smax > 0, smin / smax, 0.0)
    return np.clip(sim, 0.0, 1.0)


def jaccard(lists_a, lists_b, vocab) -> np.ndarray:
    A = weight_matrix(lists_a, vocab, None, alpha=0.0, use_idf=False)
    B = weight_matrix(lists_b, vocab, None, alpha=0.0, use_idf=False)
    A.data[:] = 1.0
    B.data[:] = 1.0
    return ruzicka(A, B)


def tfidf_cosine(lists_a, lists_b, vocab, idf) -> np.ndarray:
    A = weight_matrix(lists_a, vocab, idf, alpha=0.0)
    B = weight_matrix(lists_b, vocab, idf, alpha=0.0)

    def norm(M):
        n = np.sqrt(np.asarray(M.multiply(M).sum(axis=1)).ravel())
        n[n == 0] = 1
        return sparse.diags(1 / n) @ M

    return (norm(A) @ norm(B).T).toarray()


class FormulaIndex:
    """Holds the vocab, idf and weight matrix for a set of products."""

    def __init__(self, lists, alpha: float = 0.5, use_idf: bool = True):
        self.lists = list(lists)
        self.alpha = alpha
        self.use_idf = use_idf
        self.vocab = build_vocab(self.lists)
        self.idf = idf_weights(self.lists, self.vocab)
        self.X = weight_matrix(self.lists, self.vocab, self.idf, alpha, use_idf)

    def transform(self, lists) -> sparse.csr_matrix:
        return weight_matrix(lists, self.vocab, self.idf, self.alpha, self.use_idf)

    def similarity_matrix(self) -> np.ndarray:
        return ruzicka(self.X)

    def query(self, lists) -> np.ndarray:
        return ruzicka(self.transform(lists), self.X)


def top_shared(a: list[str], b: list[str], k: int = 5) -> pd.DataFrame:
    """Side-by-side view of the first k ingredients of two products."""
    rows = []
    for i in range(k):
        x = a[i] if i < len(a) else ""
        y = b[i] if i < len(b) else ""
        rows.append({"rank": i + 1, "product_a": x, "product_b": y, "match": x == y and x != ""})
    return pd.DataFrame(rows)


def top_k_overlap(a: list[str], b: list[str], k: int = 5) -> int:
    return len(set(a[:k]) & set(b[:k]))
