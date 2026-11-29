"""Build candidate product pairs and score them."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .actives import actives_kept
from .similarity import top_k_overlap

DUPE_TYPES_EXCLUDED = {"mini"}  # minis are the same product in a small size, not dupes


# Sizes more than this far apart (a 0.35 g pencil vs a 12 g one) are not a fair
# per-unit comparison, so those pairs fall back to the sticker price.
MAX_SIZE_RATIO = 20


def unit_price_compare(a: pd.Series, b: pd.Series) -> tuple[float | None, str]:
    """Return (price ratio cheaper/pricier on a per-unit basis, basis).

    Per-unit only when both sizes parse to the same unit and are within
    MAX_SIZE_RATIO of each other; otherwise fall back
    to the sticker price and say so."""
    if (pd.notna(a.price_per_unit) and pd.notna(b.price_per_unit) and a.size_unit == b.size_unit
            and 1 / MAX_SIZE_RATIO <= a.size_amount / b.size_amount <= MAX_SIZE_RATIO):
        return b.price_per_unit / a.price_per_unit, f"per {a.size_unit}"
    return b.price_usd / a.price_usd, "sticker price"


def candidate_pairs(df: pd.DataFrame, S: np.ndarray, min_sim: float = 0.25) -> pd.DataFrame:
    """All cross-brand, same-type pairs with similarity >= min_sim.

    Each pair is oriented so `a` is the pricier product (per unit when
    possible) and `b` is the cheaper one."""
    rows = []
    n = len(df)
    types = df.product_type.to_numpy()
    brands = df.brand_name.to_numpy()
    iu, ju = np.triu_indices(n, k=1)
    mask = (S[iu, ju] >= min_sim) & (types[iu] == types[ju]) & (brands[iu] != brands[ju])
    mask &= ~np.isin(types[iu], list(DUPE_TYPES_EXCLUDED))
    for i, j in zip(iu[mask], ju[mask]):
        a, b = df.iloc[i], df.iloc[j]
        ratio, basis = unit_price_compare(a, b)
        if ratio > 1:  # make a the pricier one
            a, b = b, a
            i, j = j, i
            ratio, basis = unit_price_compare(a, b)
        kept, missing = actives_kept(a.ingredient_list, b.ingredient_list)
        rows.append({
            "a_idx": i, "b_idx": j,
            "a_id": a.product_id, "b_id": b.product_id,
            "a_brand": a.brand_name, "a_name": a.product_name, "a_price": a.price_usd, "a_size": a["size"],
            "b_brand": b.brand_name, "b_name": b.product_name, "b_price": b.price_usd, "b_size": b["size"],
            "product_type": a.product_type,
            "similarity": float(S[i, j]),
            "top5_overlap": top_k_overlap(a.ingredient_list, b.ingredient_list, 5),
            "actives_kept": kept,
            "actives_missing": ", ".join(sorted(missing)),
            "price_ratio": ratio,
            "price_basis": basis,
            "identical_list": a.formula_key == b.formula_key,
        })
    return pd.DataFrame(rows)
