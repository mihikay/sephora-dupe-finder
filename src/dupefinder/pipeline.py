"""Run everything end to end and write the outputs."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import analysis, charts
from .actives import active_classes
from .dupes import ALPHA, THRESHOLDS, attach_labels, find_dupes, popular_dupes, tier_check
from .load import RAW_PATH, load_products
from .similarity import FormulaIndex
from .validate import label_auc, run_validation

OUT = Path("data/processed")
FIG = Path("reports/figures")
LABELS = {"skincare": Path("data/labels/hand_labels.csv"), "makeup": Path("data/labels/hand_labels_makeup.csv")}
CATEGORIES = ("skincare", "makeup")


def log(msg: str):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def build(raw_path: Path | str = RAW_PATH, category: str = "skincare"):
    """Load, clean and score. Returns (df, funnel, S)."""
    df, funnel = load_products(raw_path, category=category)
    S = FormulaIndex(df.ingredient_list.tolist(), alpha=ALPHA).similarity_matrix()
    return df, funnel, S


def wilson(k: int, n: int, z: float = 1.96) -> list[float]:
    """95% Wilson interval for a proportion."""
    if n == 0:
        return [float("nan"), float("nan")]
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [float(c - h), float(c + h)]


def run_category(category: str, raw_path, quick: bool) -> dict:
    out, fig = OUT / category, FIG / category
    out.mkdir(parents=True, exist_ok=True)
    fig.mkdir(parents=True, exist_ok=True)
    dupe_min, close_min = THRESHOLDS[category]
    noun = category

    log(f"[{category}] Loading and cleaning products")
    df, funnel, S = build(raw_path, category)
    log(f"  {len(df):,} products with one clean formula, {funnel['unique_ingredient_names']:,} unique ingredients")

    log(f"[{category}] Finding dupes")
    lp = LABELS[category]
    labels = pd.read_csv(lp) if lp.exists() else pd.DataFrame(columns=["a_id", "b_id", "label"])
    dupes = attach_labels(find_dupes(df, S, category=category), labels)
    check = tier_check(dupes) if (dupes.hand_label != "").any() else pd.DataFrame()
    unlabeled_dupe_tier = int(((dupes.tier == "dupe") & (dupes.hand_label == "")).sum())
    popular = popular_dupes(df, dupes, top_n=100)

    log(f"[{category}] Validating the similarity method")
    val, val_meta = run_validation(df, n_samples=200 if quick else 500)
    auc = label_auc(df, labels) if len(labels) else pd.DataFrame()

    log(f"[{category}] Clustering into formula families")
    fam = analysis.formula_families(df, S, cut=dupe_min)
    df["formula_family"] = fam
    fams = analysis.family_summary(df, fam)
    cross = fams[fams.n_brands > 1].copy()
    cross["same_parent_company"] = cross.brands.map(lambda b: analysis.same_parent(b.split(",")))
    dupes["same_parent_company"] = [analysis.same_parent([a, b]) for a, b in zip(dupes.a_brand, dupes.b_brand)]
    popular["same_parent_company"] = [analysis.same_parent([a, b]) for a, b in zip(popular.a_brand, popular.b_brand)]

    log(f"[{category}] Running statistics")
    svp = analysis.similarity_vs_price(df, S, n_perm=199 if quick else 999, dupe_min=dupe_min)
    r2 = analysis.what_drives_price(df)
    prem = analysis.active_premiums(df) if category == "skincare" else pd.DataFrame()

    log(f"[{category}] Drawing charts")
    d_tier = dupes[dupes.tier == "dupe"]
    confirmed = d_tier[d_tier.hand_label == "dupe"]
    if category == "skincare":
        show = confirmed[confirmed.saves_money]
        title = "Hand-checked skincare dupes: price per 100 mL, pricier product vs. its dupe"
    else:
        show = popular[(popular.tier == "dupe") & (popular.hand_label == "dupe")]
        title = "Most-loved makeup vs. its hand-checked dupe (unit price)"
    charts.savings_chart(show, df, fig / "dupe_savings.png", title=title)
    if len(auc):
        charts.method_comparison_chart(auc, fig / "method_comparison.png")
    charts.order_test_chart(val, fig / "order_test.png")
    charts.drivers_chart(r2, fig / "price_drivers.png",
                         title=f"{noun.capitalize()}: brand vs. formula as a predictor of price")
    charts.similarity_vs_price_chart(df, S, fig / "similarity_vs_price.png", dupe_min=dupe_min,
                                     title=f"{noun.capitalize()}: near-identical formulas still differ in price "
                                           f"by {svp['median_price_ratio_dupe_pairs']:.1f}× (median)")
    if len(prem):
        charts.premiums_chart(prem, fig / "active_premiums.png")
    charts.price_by_type_chart(df, fig / "price_by_type.png")
    xy = charts.formula_map_chart(df, S, dupes, fig / "formula_map.png",
                                  title=f"Map of {len(df):,} {noun} formulas (t-SNE): close dots have similar labels")

    log(f"[{category}] Writing dashboard-ready files")
    products = pd.DataFrame({
        "product_id": df.product_id, "category": category, "brand": df.brand_name, "product_name": df.product_name,
        "product_type": df.product_type, "sephora_category": df.tertiary_category.fillna(df.secondary_category),
        "price_usd": df.price_usd, "size_text": df["size"], "size_amount": df.size_amount, "size_unit": df.size_unit,
        "price_per_100_units": df.price_per_unit * 100, "rating": df.rating, "reviews": df.reviews,
        "loves_count": df.loves_count, "n_ingredients": df.n_ingredients,
        "top5_ingredients": df.ingredient_list.map(lambda l: "; ".join(l[:5])),
        "actives": df.ingredient_list.map(lambda l: "; ".join(sorted(active_classes(l)))),
        "formula_family": df.formula_family, "map_x": xy[:, 0], "map_y": xy[:, 1],
        "ingredients_clean": df.ingredient_list.map("; ".join),
    })
    products.to_csv(out / "products_clean.csv", index=False)
    long = pd.DataFrame([(pid, r + 1, n) for pid, lst in zip(df.product_id, df.ingredient_list)
                         for r, n in enumerate(lst)], columns=["product_id", "rank", "ingredient"])
    long.to_csv(out / "ingredients_long.csv", index=False)
    dupe_cols = ["tier", "similarity", "hand_label", "product_type", "a_id", "a_brand", "a_name", "a_price", "a_size",
                 "b_id", "b_brand", "b_name", "b_price", "b_size", "price_basis", "savings_pct", "saves_money",
                 "top5_overlap", "actives_kept", "actives_missing", "identical_list", "same_parent_company"]
    dupes[dupe_cols].to_csv(out / "dupe_pairs.csv", index=False)
    popular[["popularity_rank", "a_loves"] + dupe_cols].to_csv(out / "popular_item_dupes.csv", index=False)
    cross.to_csv(out / "cross_brand_families.csv", index=False)
    val.to_csv(out / "validation_synthetic.csv", index=False)
    if len(auc):
        auc.to_csv(out / "validation_hand_labels.csv", index=False)
    r2.to_csv(out / "price_drivers_r2.csv", index=False)
    if len(prem):
        prem.to_csv(out / "active_premiums.csv", index=False)

    # Precision of the dupe tier from hand labels (a full count for skincare, a sample for makeup).
    lab_d = d_tier[d_tier.hand_label != ""]
    k = int((lab_d.hand_label == "dupe").sum())
    pop_d = popular[popular.tier == "dupe"]
    pop_conf = pop_d[pop_d.hand_label == "dupe"]
    summary = {
        "category": category,
        "funnel": funnel,
        "similarity": {"method": "order-aware weighted Jaccard with idf", "alpha": ALPHA,
                       "dupe_min": dupe_min, "close_min": close_min},
        "dupes": {
            "dupe_tier_pairs": int(len(d_tier)),
            "close_match_pairs": int((dupes.tier == "close match").sum()),
            "dupe_tier_saving_money": int(d_tier.saves_money.sum()),
            "median_savings_dupe_tier": float(d_tier.savings_pct.median()) if len(d_tier) else None,
            "dupe_tier_same_parent_company": int(d_tier.same_parent_company.sum()),
            "unlabeled_dupe_tier_pairs": unlabeled_dupe_tier,
            "labeled_dupe_tier_pairs": int(len(lab_d)),
            "dupe_tier_precision": k / len(lab_d) if len(lab_d) else None,
            "dupe_tier_precision_ci95": wilson(k, len(lab_d)),
            "confirmed_dupes": int(len(confirmed)),
            "confirmed_median_savings": float(confirmed.savings_pct.median()) if len(confirmed) else None,
            "confirmed_savings_range": [float(confirmed.savings_pct.min()), float(confirmed.savings_pct.max())] if len(confirmed) else None,
            "confirmed_same_parent_company": int(confirmed.same_parent_company.sum()),
            "confirmed_price_basis_counts": confirmed.price_basis.value_counts().to_dict(),
            "tier_vs_hand_labels": check.reset_index().to_dict(orient="records") if len(check) else [],
        },
        "popular": {
            "top_n": 100,
            "with_dupe_or_close_match": int(len(popular)),
            "with_dupe_tier_match": int(len(pop_d)),
            "dupe_tier_confirmed": int(len(pop_conf)),
            "confirmed_median_savings": float(pop_conf.savings_pct.median()) if len(pop_conf) else None,
            "confirmed_same_parent_company": int(pop_conf.same_parent_company.sum()),
        },
        "families": {
            "families_with_2plus_products": int(len(fams)),
            "cross_brand_families": int(len(cross)),
            "cross_brand_same_parent": int(cross.same_parent_company.sum()),
        },
        "validation": {"synthetic": val.to_dict(orient="records"), "meta": val_meta,
                       "hand_label_auc": auc.to_dict(orient="records") if len(auc) else [],
                       "n_hand_labels": int(len(labels)),
                       "hand_label_counts": labels.label.value_counts().to_dict() if len(labels) else {}},
        "stats": {"similarity_vs_price": svp, "price_drivers_r2": r2.to_dict(orient="records"),
                  "active_premiums": prem.to_dict(orient="records")},
    }
    with open(out / "summary.json", "w") as f:
        json.dump(summary, f, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    return {"summary": summary, "dupes": dupes, "popular": popular, "df": df}


def write_tableau_files(results: dict, out: Path = OUT / "tableau"):
    """Stack both categories into three files that load straight into Tableau or Power BI."""
    out.mkdir(parents=True, exist_ok=True)
    prods, pairs, ings = [], [], []
    for cat in results:
        d = OUT / cat
        prods.append(pd.read_csv(d / "products_clean.csv"))
        p = pd.read_csv(d / "dupe_pairs.csv")
        p.insert(0, "category", cat)
        pairs.append(p)
        i = pd.read_csv(d / "ingredients_long.csv")
        i.insert(0, "category", cat)
        ings.append(i)
    products = pd.concat(prods, ignore_index=True)
    pairs = pd.concat(pairs, ignore_index=True)
    # Unit prices for both sides, only where the pair was compared per mL or per gram.
    ppu = products.set_index("product_id").price_per_100_units
    unit = pairs.price_basis.isin(["per ml", "per g"])
    pairs["a_price_per_100"] = pairs.a_id.map(ppu).where(unit).round(2)
    pairs["b_price_per_100"] = pairs.b_id.map(ppu).where(unit).round(2)
    pairs["dollars_saved"] = (pairs.a_price - pairs.b_price).round(2)
    pairs["pair"] = pairs.a_brand + " " + pairs.a_name + " -> " + pairs.b_brand + " " + pairs.b_name
    pop = pd.concat([pd.read_csv(OUT / c / "popular_item_dupes.csv")[["a_id", "b_id", "popularity_rank"]]
                     for c in results], ignore_index=True)
    pairs = pairs.merge(pop, on=["a_id", "b_id"], how="left")
    products.to_csv(out / "products.csv", index=False)
    pairs.to_csv(out / "dupe_pairs.csv", index=False)
    pd.concat(ings, ignore_index=True).to_csv(out / "ingredients.csv", index=False)


def run(raw_path: Path | str = RAW_PATH, quick: bool = False, categories=CATEGORIES) -> dict:
    results = {c: run_category(c, raw_path, quick) for c in categories}
    write_tableau_files(results)
    from .report import write_report
    write_report(results, Path("reports/dashboard.html"))
    log("Done. Outputs in data/processed/<category>/, reports/figures/<category>/ and reports/dashboard.html")
    return {c: r["summary"] for c, r in results.items()}
