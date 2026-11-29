"""Checks that the similarity score behaves the way a dupe finder needs.

1. Noisy-copy test: take a real product, make a realistic variant (swap a few
   neighbours, drop or add a few minor ingredients near the bottom of the
   label), and see whether the original comes back as the #1 match among all
   2,000+ products. A good score should survive small label differences.
2. Shuffle test: same ingredient names, scrambled order. That is a different
   recipe (different concentrations), so a good score should drop. Order-blind
   methods score it a perfect 1.0.
3. Same-product test: real pairs from the data that are the same product sold
   in two sizes (full size vs mini, refills) but whose labels differ slightly.

Every method is run on the same seeded samples so the comparison is fair.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from .similarity import FormulaIndex, jaccard, tfidf_cosine


def perturb(lst: list[str], rng: np.random.Generator, pool: list[str], pool_p: np.ndarray) -> list[str]:
    v = list(lst)
    n = len(v)
    # One neighbour swap in ranks 2-6 for a third of products.
    if rng.random() < 0.33 and n > 6:
        i = int(rng.integers(1, 5))
        v[i], v[i + 1] = v[i + 1], v[i]
    # A few neighbour swaps below rank 8 (order is loose near the bottom).
    for _ in range(max(1, n // 6)):
        if n > 9:
            i = int(rng.integers(8, n - 1))
            v[i], v[i + 1] = v[i + 1], v[i]
    # Drop 1-3 minor ingredients.
    for _ in range(int(rng.integers(1, 4))):
        if len(v) > 10:
            v.pop(int(rng.integers(8, len(v))))
    # Add 1-3 ingredients drawn by how common they are, near the bottom.
    present = set(v)
    for _ in range(int(rng.integers(1, 4))):
        for _try in range(20):
            cand = pool[int(rng.choice(len(pool), p=pool_p))]
            if cand not in present:
                pos = int(rng.integers(min(8, len(v)), len(v) + 1))
                v.insert(pos, cand)
                present.add(cand)
                break
    return v


def method_scores(name: str, queries, catalog, index_cache) -> np.ndarray:
    """Return a (len(queries), len(catalog)) similarity matrix for one method."""
    if name == "jaccard (order-blind)":
        idx = index_cache.setdefault("base", FormulaIndex(catalog, alpha=0.0))
        return jaccard(queries, catalog, idx.vocab)
    if name == "tf-idf cosine (order-blind)":
        idx = index_cache.setdefault("base", FormulaIndex(catalog, alpha=0.0))
        return tfidf_cosine(queries, catalog, idx.vocab, idx.idf)
    m = re.match(r"weighted jaccard, alpha=([\d.]+)(, no idf)?", name)
    alpha, use_idf = float(m.group(1)), m.group(2) is None
    idx = index_cache.setdefault(name, FormulaIndex(catalog, alpha=alpha, use_idf=use_idf))
    return idx.query(queries)


METHODS = [
    "jaccard (order-blind)",
    "tf-idf cosine (order-blind)",
    "weighted jaccard, alpha=0.0",
    "weighted jaccard, alpha=0.25",
    "weighted jaccard, alpha=0.5",
    "weighted jaccard, alpha=0.75",
    "weighted jaccard, alpha=1.0",
    "weighted jaccard, alpha=1.5",
    "weighted jaccard, alpha=0.5, no idf",
]


def same_product_pairs(df: pd.DataFrame) -> list[tuple[int, int]]:
    def base(n):
        n = n.lower()
        n = re.sub(r"\b(mini|travel size|travel-size|refill|jumbo|supersize|value size|deluxe)\b", "", n)
        return re.sub(r"[^a-z0-9]+", " ", n).strip()

    pairs = []
    keyed = df.assign(_b=df.product_name.map(base))
    for _, g in keyed.groupby(["brand_name", "_b"]):
        if len(g) < 2:
            continue
        idx = list(g.index)
        for a in range(len(idx)):
            for b in range(a + 1, len(idx)):
                i, j = idx[a], idx[b]
                if df.formula_key[i] != df.formula_key[j]:
                    pairs.append((i, j))
    return pairs


def run_validation(df: pd.DataFrame, n_samples: int = 500, seed: int = 7) -> tuple[pd.DataFrame, dict]:
    rng = np.random.default_rng(seed)
    catalog = df.ingredient_list.tolist()
    keys = df.formula_key.to_numpy()
    eligible = np.flatnonzero(df.n_ingredients.to_numpy() >= 12)
    picks = rng.choice(eligible, size=min(n_samples, len(eligible)), replace=False)

    freq: dict[str, int] = {}
    for lst in catalog:
        for n in lst:
            freq[n] = freq.get(n, 0) + 1
    pool = list(freq)
    pool_p = np.array([freq[p] for p in pool], dtype=float)
    pool_p /= pool_p.sum()

    noisy = [perturb(catalog[i], rng, pool, pool_p) for i in picks]
    shuffled = [list(rng.permutation(catalog[i])) for i in picks]
    originals = [catalog[i] for i in picks]

    pairs = same_product_pairs(df)
    pa = [catalog[i] for i, _ in pairs]
    pb = [catalog[j] for _, j in pairs]

    cache: dict = {}
    rows = []
    for m in METHODS:
        S = method_scores(m, noisy, catalog, cache)
        hits, rr = [], []
        for q, i in enumerate(picks):
            target = S[q, keys == keys[i]].max()
            rank = int((S[q] > target + 1e-12).sum()) + 1  # ties go in our favour only if exact
            hits.append(rank == 1)
            rr.append(1.0 / rank)
        noisy_self = np.array([S[q, i] for q, i in enumerate(picks)])
        # Shuffle test: similarity of each original to its own scrambled version.
        sh = np.array([method_scores(m, [s], [o], {})[0, 0] for s, o in zip(shuffled[:150], originals[:150])])
        # Same-product pairs from the data.
        sp = np.array([method_scores(m, [a], [b], {})[0, 0] for a, b in zip(pa, pb)]) if pairs else np.array([])
        rows.append({
            "method": m,
            "noisy_copy_found_first": np.mean(hits),
            "noisy_copy_mrr": np.mean(rr),
            "noisy_copy_mean_score": noisy_self.mean(),
            "shuffled_copy_mean_score": sh.mean(),
            "gap_noisy_minus_shuffled": noisy_self[:150].mean() - sh.mean(),
            "same_product_pairs_median_score": float(np.median(sp)) if len(sp) else np.nan,
        })
    meta = {"n_noisy_samples": int(len(picks)), "n_shuffle_samples": 150, "n_same_product_pairs": len(pairs),
            "seed": seed}
    return pd.DataFrame(rows), meta


def label_auc(df: pd.DataFrame, labels: pd.DataFrame) -> pd.DataFrame:
    """ROC AUC of each method on the hand-labeled pairs.

    Note: the labels were made by reading the top of each ingredient list, so
    they share the assumption that label order matters. Read the gap between
    order-aware and order-blind methods with that in mind."""
    from sklearn.metrics import roc_auc_score

    from .similarity import ruzicka

    pos = {p: i for i, p in enumerate(df.product_id)}
    labels = labels[labels.a_id.isin(pos) & labels.b_id.isin(pos)]
    A = [df.ingredient_list[pos[x]] for x in labels.a_id]
    B = [df.ingredient_list[pos[x]] for x in labels.b_id]
    catalog = df.ingredient_list.tolist()
    y_dupe = (labels.label == "dupe").to_numpy()
    y_any = (labels.label != "different").to_numpy()
    base = FormulaIndex(catalog, alpha=0.0)
    rows = []
    for m in METHODS:
        if m.startswith("weighted"):
            mm = re.match(r"weighted jaccard, alpha=([\d.]+)(, no idf)?", m)
            idx = FormulaIndex(catalog, alpha=float(mm.group(1)), use_idf=mm.group(2) is None)
            s = np.array([ruzicka(idx.transform([a]), idx.transform([b]))[0, 0] for a, b in zip(A, B)])
        elif m.startswith("jaccard"):
            s = np.array([jaccard([a], [b], base.vocab)[0, 0] for a, b in zip(A, B)])
        else:
            s = np.array([tfidf_cosine([a], [b], base.vocab, base.idf)[0, 0] for a, b in zip(A, B)])
        rows.append({"method": m, "auc_dupe_vs_rest": roc_auc_score(y_dupe, s),
                     "auc_dupe_or_similar_vs_different": roc_auc_score(y_any, s), "n_pairs": len(s)})
    return pd.DataFrame(rows)
