"""Turn scored pairs into a dupe list with tiers and savings.

Tiers (similarity is the order-aware weighted Jaccard, alpha=0.75):
  dupe          >= 0.45  near-identical base and the same main ingredients
  close match   >= 0.35  same kind of formula; read both labels before switching

The cut-offs were picked on hand-labeled pairs (data/labels/hand_labels.csv).
Every cross-brand pair at or above 0.45 is in that file, so the precision of the
"dupe" tier is a full count, not an estimate from a sample.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from .pairs import candidate_pairs

ALPHA = 0.75
DUPE_MIN = 0.45   # skincare cut-offs (kept as module names for backwards compatibility)
CLOSE_MIN = 0.35
# Makeup bases are more standardised (most liquid liners share one polymer
# system, most mascaras one wax system), so the same score means less. The
# makeup cut-offs were set from data/labels/hand_labels_makeup.csv.
THRESHOLDS = {"skincare": (0.45, 0.35), "makeup": (0.55, 0.45)}
MIN_SAVINGS = 0.10  # the cheaper product must cost at least 10% less to count as a saving

MINI = re.compile(r"\bmini\b", re.I)


def tier(sim: float, category: str = "skincare") -> str:
    dupe_min, close_min = THRESHOLDS[category]
    if sim >= dupe_min:
        return "dupe"
    if sim >= close_min:
        return "close match"
    return "not a dupe"


def find_dupes(df: pd.DataFrame, S: np.ndarray, min_sim: float | None = None,
               category: str = "skincare") -> pd.DataFrame:
    """Cross-brand, same-type pairs above `min_sim`, oriented pricier -> cheaper.

    Minis are left out (a mini is the same product in a smaller size). When the
    same formula is sold in several sizes, only the pair with the biggest
    saving is kept, so one formula pair is counted once."""
    if min_sim is None:
        min_sim = THRESHOLDS[category][1]
    keep = ~df.product_name.str.contains(MINI) & ~df.product_type.isin(["mini", "other"])
    sub = df[keep]
    idx = sub.index.to_numpy()
    P = candidate_pairs(sub.reset_index(drop=True), S[np.ix_(idx, idx)], min_sim=min_sim)
    if P.empty:
        return P
    # Map local indices back to the full frame.
    P["a_idx"] = idx[P.a_idx.to_numpy()]
    P["b_idx"] = idx[P.b_idx.to_numpy()]
    P["tier"] = P.similarity.map(lambda x: tier(x, category))
    P["savings_pct"] = 1 - P.price_ratio
    P["a_formula"] = df.formula_key.to_numpy()[P.a_idx]
    P["b_formula"] = df.formula_key.to_numpy()[P.b_idx]
    # On a tie in saving (e.g. one brand sells the same formula under two names),
    # keep the more-loved product, with a stable sort so reruns give the same pair.
    P["_loves"] = df.loves_count.fillna(0).to_numpy()[P.a_idx] + df.loves_count.fillna(0).to_numpy()[P.b_idx]
    P = (P.sort_values(["savings_pct", "_loves"], ascending=False, kind="mergesort")
          .drop_duplicates(subset=["a_formula", "b_formula"])
          .drop(columns=["a_formula", "b_formula", "_loves"]))
    P["saves_money"] = P.savings_pct >= MIN_SAVINGS
    return P.sort_values(["similarity"], ascending=False).reset_index(drop=True)


def attach_labels(P: pd.DataFrame, labels: pd.DataFrame) -> pd.DataFrame:
    lab = {}
    for _, r in labels.iterrows():
        lab[(r.a_id, r.b_id)] = r.label
        lab[(r.b_id, r.a_id)] = r.label
    P = P.copy()
    P["hand_label"] = [lab.get((a, b), "") for a, b in zip(P.a_id, P.b_id)]
    return P


def tier_check(P: pd.DataFrame) -> pd.DataFrame:
    """How the hand labels line up with each tier."""
    lab = P[P.hand_label != ""]
    out = (lab.groupby(["tier", "hand_label"]).size().unstack(fill_value=0)
           .reindex(columns=["dupe", "similar", "different"], fill_value=0))
    out["pairs_in_tier"] = P.groupby("tier").size().reindex(out.index)
    out["labeled"] = out[["dupe", "similar", "different"]].sum(axis=1)
    out["share_labeled_dupe"] = out["dupe"] / out["labeled"]
    return out


def popular_dupes(df: pd.DataFrame, dupes: pd.DataFrame, top_n: int = 100) -> pd.DataFrame:
    """For the top_n most-loved products (Sephora "loves"), the best cheaper
    match: the dupe-tier match with the biggest saving, or else the closest
    close match."""
    ok = ~df.product_name.str.contains(MINI) & ~df.product_type.isin(["mini", "other"])
    top = df[ok].sort_values("loves_count", ascending=False).head(top_n)
    rank = {pid: i + 1 for i, pid in enumerate(top.product_id)}
    # Prefer a dupe-tier match; among those, the biggest saving. Otherwise the closest close match.
    cand = dupes[dupes.a_id.isin(rank) & dupes.saves_money].copy()
    cand["_is_dupe"] = cand.tier == "dupe"
    cand["_key"] = np.where(cand._is_dupe, cand.savings_pct, cand.similarity)
    best = (cand.sort_values(["_is_dupe", "_key"], ascending=False)
            .drop_duplicates("a_id").drop(columns=["_is_dupe", "_key"]))
    best["popularity_rank"] = best.a_id.map(rank)
    best["a_loves"] = best.a_id.map(df.set_index("product_id").loves_count)
    return best.sort_values("popularity_rank").reset_index(drop=True)
