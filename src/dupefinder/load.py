"""Load the Sephora product file, keep comparable skincare, and add clean fields."""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

from .clean import corpus_repair, parse_ingredients

RAW_PATH = Path("data/raw/product_info.csv")

# Product types where "same formula, lower price" makes sense.
EXCLUDE_SECONDARY = {
    "Value & Gift Sets",  # kits: several formulas in one listing
    "High Tech Tools",    # devices
    "Wellness",           # supplements and ingestibles
    "Shop by Concern",
}
EXCLUDE_TERTIARY = {"Facial Rollers", "Teeth Whitening", "Blotting Papers", "Beauty Supplements",
                    "Holistic Wellness"}

# Coarser product type used for "same kind of product" checks.
TYPE_GROUPS = {
    "Moisturizers": "moisturizer", "Night Creams": "moisturizer", "Face Oils": "face oil",
    "Mists & Essences": "toner/essence", "Toners": "toner/essence", "BB & CC Creams": "moisturizer",
    "Decollete & Neck Creams": "moisturizer", "Face Serums": "serum", "Blemish & Acne Treatments": "serum",
    "Facial Peels": "peel/exfoliant", "Exfoliators": "peel/exfoliant", "Face Wash & Cleansers": "cleanser",
    "Makeup Removers": "cleanser", "Face Wipes": "cleanser", "Face Masks": "mask", "Sheet Masks": "mask",
    "Eye Creams & Treatments": "eye care", "Eye Masks": "eye care", "Face Sunscreen": "sunscreen",
    "Body Sunscreen": "sunscreen", "For Face": "self tanner", "For Body": "self tanner",
    "Anti-Aging": "serum",
    # Men's skincare aisle
    "Moisturizer & Treatments": "moisturizer", "Face Wash": "cleanser", "Eye Cream": "eye care",
    "Sunscreen": "sunscreen",
}
SECONDARY_FALLBACK = {
    "Moisturizers": "moisturizer", "Treatments": "serum", "Cleansers": "cleanser", "Eye Care": "eye care",
    "Masks": "mask", "Sunscreen": "sunscreen", "Lip Balms & Treatments": "lip care",
    "Self Tanners": "self tanner", "Mini Size": "mini", "Skincare": "mini",
}

# Makeup: compare like with like. Shade-only and tool categories are left out.
MAKEUP_EXCLUDE_SECONDARY = {"Brushes & Applicators", "Accessories", "Value & Gift Sets", "Makeup Palettes"}
MAKEUP_EXCLUDE_TERTIARY = {"False Eyelashes", "Sponges & Applicators", "Face Sets", "Eye Sets", "Lip Sets",
                           "Cheek Palettes", "Brush Cleaners", "Brush Sets", "Eyelash Curlers",
                           "Makeup Bags & Travel Cases", "Tweezers & Eyebrow Tools", "Blotting Papers",
                           "Lip Brushes", "Face Brushes", "Eye Brushes"}
MAKEUP_TYPES = {
    "Foundation": "foundation", "Concealer": "concealer", "Under-Eye Concealer": "concealer",
    "Tinted Moisturizer": "tinted moisturizer", "BB & CC Cream": "tinted moisturizer",
    "Face Primer": "face primer", "Eye Primer": "eye primer", "Color Correct": "color corrector",
    "Mascara": "mascara", "Eyeliner": "eyeliner", "Eyebrow": "brow", "Eyeshadow": "eyeshadow",
    "Eye Palettes": "eyeshadow palette", "Blush": "blush", "Bronzer": "bronzer", "Contour": "bronzer",
    "Highlighter": "highlighter", "Lipstick": "lipstick", "Liquid Lipstick": "liquid lipstick",
    "Lip Stain": "liquid lipstick", "Lip Gloss": "lip gloss", "Lip Plumper": "lip gloss",
    "Lip Balm & Treatment": "lip balm", "Lip Liner": "lip liner", "Makeup Removers": "makeup remover",
}


def makeup_type(row) -> str:
    t = row["tertiary_category"]
    if t == "Setting Spray & Powder":
        return "setting spray" if re.search(r"spray|mist|fix", str(row["product_name"]), re.I) else "setting powder"
    if row["secondary_category"] == "Nail":
        return "nail"
    if row["primary_category"] == "Mini Size":
        return "mini"
    return MAKEUP_TYPES.get(t, "other")


ML_PER_FL_OZ = 29.5735
G_PER_OZ = 28.3495


def parse_size_ml(size) -> tuple[float | None, str | None]:
    """Return (amount, unit) with unit 'ml' or 'g' using the metric part when present.

    Grams and millilitres are kept apart on purpose: we only compare price per
    unit when both products use the same unit.
    """
    if not isinstance(size, str):
        return None, None
    s = size.lower().replace(",", ".")
    # Several metric amounts (e.g. "2.9 g gel / 0.2 g pencil") mean a multi-part
    # product with no single size, so no unit price.
    if len(re.findall(r"(?:\d*\.)?\d+\s*(?:ml|millilit|g\b|grams?\b)", s)) > 1:
        return None, None
    amount, unit = _parse_metric_or_oz(s)
    # When the label gives the same measure twice (fluid ounces and mL, or
    # ounces and grams), the two should roughly agree. If one is off by more than
    # 2x (e.g. "0.01 oz / 0.034 g"), one of them is a typo, so the size is skipped.
    # Plain "oz" next to mL is weight next to volume, so those are not compared.
    # The 2x margin allows for ounces rounded to one or two digits.
    fl = re.search(r"(\d*\.\d+|\d+(?:\.\d+)?)\s*fl\.?\s*oz", s)
    oz = re.search(r"(\d*\.\d+|\d+(?:\.\d+)?)\s*oz", s)
    ref = None
    if amount and unit == "ml" and fl:
        ref = float(fl.group(1)) * ML_PER_FL_OZ
    elif amount and unit == "g" and oz and not fl:
        ref = float(oz.group(1)) * G_PER_OZ
    if ref and not (0.5 <= amount / ref <= 2):
        return None, None
    return amount, unit


def _parse_metric_or_oz(s: str) -> tuple[float | None, str | None]:
    m = re.search(r"(\d*\.\d+|\d+(?:\.\d+)?)\s*(ml|millilit)", s)
    if m:
        return float(m.group(1)), "ml"
    m = re.search(r"(\d*\.\d+|\d+(?:\.\d+)?)\s*l\b", s)
    if m:
        return float(m.group(1)) * 1000, "ml"
    m = re.search(r"(\d*\.\d+|\d+(?:\.\d+)?)\s*(g|gram)s?\b", s)
    if m:
        return float(m.group(1)), "g"
    m = re.search(r"(\d*\.\d+|\d+(?:\.\d+)?)\s*fl\.?\s*oz", s)
    if m:
        return round(float(m.group(1)) * ML_PER_FL_OZ, 1), "ml"
    m = re.search(r"(\d*\.\d+|\d+(?:\.\d+)?)\s*oz", s)
    if m:  # plain "oz" on skincare labels is usually weight
        return round(float(m.group(1)) * G_PER_OZ, 1), "g"
    return None, None


def product_type(row) -> str:
    t = TYPE_GROUPS.get(row["tertiary_category"])
    if t:
        return t
    return SECONDARY_FALLBACK.get(row["secondary_category"], "other")


def load_products(path: Path | str = RAW_PATH, category: str = "skincare") -> tuple[pd.DataFrame, dict]:
    """Return (products, funnel) where funnel counts every filtering step.

    category is "skincare" or "makeup"."""
    raw = pd.read_csv(path)
    funnel = {"all_products": len(raw)}
    makeup = category == "makeup"
    if makeup:
        df = raw[(raw.primary_category == "Makeup")
                 | ((raw.primary_category == "Mini Size") & (raw.secondary_category == "Makeup"))].copy()
        funnel["makeup_listings"] = len(df)
        df = df[~df.secondary_category.isin(MAKEUP_EXCLUDE_SECONDARY) & ~df.tertiary_category.isin(MAKEUP_EXCLUDE_TERTIARY)]
        funnel["after_removing_tools_sets_palettes"] = len(df)
    elif category == "skincare":
        df = raw[(raw.primary_category == "Skincare")
                 | ((raw.primary_category == "Mini Size") & (raw.secondary_category == "Skincare"))
                 | ((raw.primary_category == "Men") & (raw.secondary_category == "Skincare"))].copy()
        funnel["skincare_listings"] = len(df)
        df = df[~df.secondary_category.isin(EXCLUDE_SECONDARY) & ~df.tertiary_category.isin(EXCLUDE_TERTIARY)]
        funnel["after_removing_kits_tools_supplements"] = len(df)
    else:
        raise ValueError(f"unknown category {category!r}")
    df = df[df.ingredients.notna() & df.price_usd.notna()]
    funnel["has_ingredients_and_price"] = len(df)

    parsed = df.ingredients.map(lambda x: parse_ingredients(x, makeup=makeup))
    df["ingredient_list"] = parsed.map(lambda t: t[0])
    df["parse_status"] = parsed.map(lambda t: t[1]["status"])
    df["kit_headers"] = parsed.map(lambda t: "; ".join(t[1]["headers"]))
    df["claims_removed"] = parsed.map(lambda t: len(t[1]["claims"]))
    funnel["parse_status_counts"] = df.parse_status.value_counts().to_dict()
    df = df[df.parse_status.isin(["ok", "shades_merged"])].copy()
    funnel["single_clean_formula"] = len(df)

    repaired, stats = corpus_repair(df.ingredient_list.tolist())
    df["ingredient_list"] = repaired
    funnel.update(stats)

    df["n_ingredients"] = df.ingredient_list.map(len)
    df["product_type"] = df.apply(makeup_type if makeup else product_type, axis=1)
    df["category"] = category
    sizes = df["size"].map(parse_size_ml)
    df["size_amount"] = sizes.map(lambda t: t[0])
    df["size_unit"] = sizes.map(lambda t: t[1])
    df["price_per_unit"] = np.where(df.size_amount.gt(0), df.price_usd / df.size_amount, np.nan)
    # Formula fingerprint: identical cleaned lists get the same id.
    df["formula_key"] = df.ingredient_list.map(lambda l: "|".join(l))
    df = df.reset_index(drop=True)
    funnel["has_parsed_size"] = int(df.size_amount.notna().sum())
    return df, funnel
