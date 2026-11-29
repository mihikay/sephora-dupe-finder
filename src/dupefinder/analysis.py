"""Clustering and statistics."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold, cross_val_score
from sklearn.preprocessing import OneHotEncoder
from scipy import sparse

from .actives import active_classes

# Parent companies, only for brands that show up in the dupe list and only
# where ownership is well documented. Ownership as of the 2023 data snapshot.
PARENT = {
    "Kiehl's Since 1851": "L'Oréal", "IT Cosmetics": "L'Oréal", "Lancôme": "L'Oréal",
    "Estée Lauder": "Estée Lauder Companies", "CLINIQUE": "Estée Lauder Companies",
    "Origins": "Estée Lauder Companies",
    "LANEIGE": "Amorepacific", "innisfree": "Amorepacific", "Sulwhasoo": "Amorepacific",
    "Kate Somerville": "Unilever",
    "Shiseido": "Shiseido Company", "WASO": "Shiseido Company", "NARS": "Shiseido Company",
    "Yves Saint Laurent": "L'Oréal", "Armani Beauty": "L'Oréal", "Urban Decay": "L'Oréal",
    "Valentino": "L'Oréal",
    "Dior": "LVMH", "Givenchy": "LVMH", "GUERLAIN": "LVMH", "Benefit Cosmetics": "LVMH",
    "MAKE UP FOR EVER": "LVMH", "Fenty Beauty by Rihanna": "LVMH", "KVD Beauty": "LVMH",
    "Bobbi Brown": "Estée Lauder Companies", "Smashbox": "Estée Lauder Companies",
    "Too Faced": "Estée Lauder Companies", "TOM FORD": "Estée Lauder Companies",
    "Charlotte Tilbury": "Puig",
}


def same_parent(brands) -> bool:
    """True when every brand maps to the same known parent company."""
    ps = {PARENT.get(b.strip()) for b in brands}
    return len(ps) == 1 and None not in ps


def formula_families(df: pd.DataFrame, S: np.ndarray, cut: float = 0.45) -> np.ndarray:
    """Average-linkage hierarchical clustering on distance = 1 - similarity,
    cut so products in one family are on average at least `cut` similar."""
    D = 1 - S
    np.fill_diagonal(D, 0)
    D = (D + D.T) / 2
    Z = linkage(squareform(D, checks=False), method="average")
    return fcluster(Z, t=1 - cut, criterion="distance")


def family_summary(df: pd.DataFrame, fam: np.ndarray) -> pd.DataFrame:
    d = df.assign(family=fam)
    rows = []
    for f, g in d.groupby("family"):
        if len(g) < 2:
            continue
        ppu = g.price_per_unit.where(g.size_unit == g.size_unit.mode().iat[0]) if g.size_unit.notna().any() else g.price_per_unit
        rows.append({
            "family": int(f), "n_products": len(g), "n_brands": g.brand_name.nunique(),
            "brands": ", ".join(sorted(g.brand_name.unique())),
            "product_types": ", ".join(sorted(g.product_type.unique())),
            "example_products": " | ".join((g.brand_name + ": " + g.product_name).head(4)),
            "min_price": g.price_usd.min(), "max_price": g.price_usd.max(),
            "price_per_unit_spread": (ppu.max() / ppu.min()) if ppu.notna().sum() >= 2 else np.nan,
        })
    return pd.DataFrame(rows).sort_values(["n_brands", "n_products"], ascending=False)


def similarity_vs_price(df: pd.DataFrame, S: np.ndarray, n_perm: int = 999, seed: int = 0,
                        dupe_min: float = 0.45) -> dict:
    """Does a more similar formula mean a more similar price?

    Uses every pair of same-type, same-unit products from different brands.
    Pairs share products, so the p-value comes from a Mantel-style permutation
    test (shuffle prices across products within each product type) instead of
    a plain correlation test."""
    rng = np.random.default_rng(seed)
    ok = df.price_per_unit.notna().to_numpy()
    idx = np.flatnonzero(ok)
    sub = df.iloc[idx]
    logp = np.log(sub.price_per_unit.to_numpy())
    types = sub.product_type.to_numpy()
    units = sub.size_unit.to_numpy()
    brands = sub.brand_name.to_numpy()
    iu, ju = np.triu_indices(len(idx), k=1)
    m = ((types[iu] == types[ju]) & (units[iu] == units[ju]) & (brands[iu] != brands[ju])
         & ~np.isin(types[iu], ["mini", "other"]))
    iu, ju = iu[m], ju[m]
    sim = S[np.ix_(idx, idx)][iu, ju]
    gap = np.abs(logp[iu] - logp[ju])
    rho = stats.spearmanr(sim, gap).statistic
    # Within-type permutations keep the type structure intact.
    groups = [np.flatnonzero(types == t) for t in np.unique(types)]
    null = []
    for _ in range(n_perm):
        perm = logp.copy()
        for g in groups:
            perm[g] = perm[rng.permutation(g)]
        null.append(stats.spearmanr(sim, np.abs(perm[iu] - perm[ju])).statistic)
    null = np.array(null)
    p = (1 + np.sum(np.abs(null) >= abs(rho))) / (n_perm + 1)
    # Price gap for the most similar pairs versus all pairs.
    top = sim >= dupe_min
    return {
        "n_pairs": int(len(sim)), "spearman_rho": float(rho), "perm_p_value": float(p), "n_perm": n_perm,
        "median_price_ratio_all_pairs": float(np.exp(np.median(gap))),
        "median_price_ratio_dupe_pairs": float(np.exp(np.median(gap[top]))) if top.any() else np.nan,
        "n_dupe_level_pairs": int(top.sum()),
    }


def what_drives_price(df: pd.DataFrame, seed: int = 0) -> pd.DataFrame:
    """Cross-validated R^2 for predicting log price per mL from
    (a) the formula, (b) the brand, (c) both. Product type is in every model.

    Only products sold by volume (mL) are used so prices are comparable."""
    d = df[(df.size_unit == "ml") & df.price_per_unit.notna() & ~df.product_type.isin(["mini", "other"])].reset_index(drop=True)
    y = np.log(d.price_per_unit.to_numpy())
    docs = d.ingredient_list.map(lambda l: [f"{n}" for n in l])
    # Formula features: TF-IDF over ingredients, with top-10 ingredients counted twice
    # so the main part of the label carries more weight; plus active classes and list length.
    tf = TfidfVectorizer(analyzer=lambda l: l + [f"TOP::{n}" for n in l[:10]], min_df=3)
    Xf = tf.fit_transform(docs)
    acts = d.ingredient_list.map(active_classes)
    act_names = sorted(set().union(*acts))
    Xa = sparse.csr_matrix(np.array([[a in s for a in act_names] for s in acts], dtype=float))
    n_ing = sparse.csr_matrix(((d.n_ingredients - d.n_ingredients.mean()) / d.n_ingredients.std()).to_numpy()[:, None])
    Xt = OneHotEncoder(handle_unknown="ignore").fit_transform(d[["product_type"]])
    Xb = OneHotEncoder(handle_unknown="ignore").fit_transform(d[["brand_name"]])
    cv = KFold(5, shuffle=True, random_state=seed)
    models = {
        "product type only": Xt,
        "type + formula (ingredients, actives, list length)": sparse.hstack([Xt, Xf, Xa, n_ing]).tocsr(),
        "type + brand": sparse.hstack([Xt, Xb]).tocsr(),
        "type + brand + formula": sparse.hstack([Xt, Xb, Xf, Xa, n_ing]).tocsr(),
    }
    rows = []
    for name, X in models.items():
        r = RidgeCV(alphas=np.logspace(-2, 3, 12))
        sc = cross_val_score(r, X, y, cv=cv, scoring="r2")
        rows.append({"model": name, "cv_r2_mean": sc.mean(), "cv_r2_sd": sc.std(), "n_products": len(y)})
    return pd.DataFrame(rows)


def active_premiums(df: pd.DataFrame, min_n: int = 25) -> pd.DataFrame:
    """Price-per-mL premium linked to each active, holding product type fixed.

    OLS of log price per mL on product type dummies plus active-class dummies,
    with heteroskedasticity-robust (HC3) standard errors. These are
    associations, not causes: brands that use trendy actives may simply charge more."""
    import statsmodels.api as sm

    d = df[(df.size_unit == "ml") & df.price_per_unit.notna() & (df.product_type != "mini")].reset_index(drop=True)
    acts = d.ingredient_list.map(active_classes)
    counts = pd.Series([a for s in acts for a in s]).value_counts()
    keep = counts[counts >= min_n].index.tolist()
    X = pd.DataFrame({a: acts.map(lambda s, a=a: float(a in s)) for a in keep})
    X = pd.concat([X, pd.get_dummies(d.product_type, prefix="type", drop_first=True, dtype=float)], axis=1)
    X = sm.add_constant(X)
    fit = sm.OLS(np.log(d.price_per_unit), X).fit(cov_type="HC3")
    ci = fit.conf_int()
    out = pd.DataFrame({
        "active": keep,
        "n_products": [int(counts[a]) for a in keep],
        "premium_pct": [np.expm1(fit.params[a]) * 100 for a in keep],
        "ci_low_pct": [np.expm1(ci.loc[a, 0]) * 100 for a in keep],
        "ci_high_pct": [np.expm1(ci.loc[a, 1]) * 100 for a in keep],
        "p_value": [fit.pvalues[a] for a in keep],
    })
    # Holm correction across the actives tested.
    from statsmodels.stats.multitest import multipletests
    out["p_holm"] = multipletests(out.p_value, method="holm")[1]
    return out.sort_values("premium_pct", ascending=False).reset_index(drop=True)
