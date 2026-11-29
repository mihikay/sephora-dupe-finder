"""Command line runner.

    python -m dupefinder run              # full pipeline: clean, score, validate, charts, files
    python -m dupefinder find "protini"   # look up a product and show its closest cheaper matches
    python -m dupefinder find P427421 --all-prices
    python -m dupefinder find --category makeup "fenty pro filt'r foundation"
"""
from __future__ import annotations

import argparse
import sys
import textwrap

import numpy as np
import pandas as pd

from .dupes import MINI, THRESHOLDS, tier
from .load import RAW_PATH
from .pairs import unit_price_compare


def cmd_run(args):
    from .pipeline import run

    cats = ("skincare", "makeup") if args.category == "all" else (args.category,)
    res = run(args.data, quick=args.quick, categories=cats)
    for cat, s in res.items():
        d = s["dupes"]
        print(f"\n{cat.upper()}")
        print(f"  Products analysed:      {s['funnel']['single_clean_formula']:,}")
        print(f"  Dupe pairs:             {d['dupe_tier_pairs']}  (close matches: {d['close_match_pairs']})")
        if d["dupe_tier_precision"] is not None:
            print(f"  Hand-checked precision: {d['dupe_tier_precision']:.0%} of {d['labeled_dupe_tier_pairs']} labeled dupe-tier pairs")
        print(f"  Top-100 loved products with a confirmed dupe: {s['popular']['dupe_tier_confirmed']}")


def _pick(df: pd.DataFrame, query: str) -> int | None:
    if query.upper() in set(df.product_id):
        return int(np.flatnonzero(df.product_id == query.upper())[0])
    words = query.lower().split()
    hay = (df.brand_name + " " + df.product_name).str.lower()
    hits = df[hay.map(lambda h: all(w in h for w in words))]
    if hits.empty:
        print(f'No product matches "{query}". Try fewer words or a product id like P427421.')
        return None
    if len(hits) > 1:
        print(f'{len(hits)} products match "{query}". Showing the first; add words to narrow it down:')
        for r in hits.head(8).itertuples():
            print(f"  {r.product_id}  {r.brand_name} | {r.product_name} | ${r.price_usd:g}")
        print()
    return int(hits.index[0])


def cmd_find(args):
    from .pipeline import build

    df, _, S = build(args.data, args.category)
    dupe_min, close_min = THRESHOLDS[args.category]
    i = _pick(df, " ".join(args.query))
    if i is None:
        return 1
    a = df.iloc[i]
    print(f"{a.brand_name} | {a.product_name}")
    print(f"  ${a.price_usd:g} for {a['size']}   type: {a.product_type}")
    print("  Top of label: " + ", ".join(a.ingredient_list[:6]))
    print()
    sims = S[i].copy()
    sims[i] = -1
    ok = ((df.product_type == a.product_type) & (df.brand_name != a.brand_name)
          & ~df.product_name.str.contains(MINI)).to_numpy()
    order = [j for j in np.argsort(-sims) if ok[j]][: args.top * 4]
    rows = []
    for j in order:
        b = df.iloc[j]
        ratio, basis = unit_price_compare(a, b)
        if not args.all_prices and ratio >= 1:
            continue
        rows.append((j, sims[j], ratio, basis))
        if len(rows) >= args.top:
            break
    if not rows:
        print("No cheaper product of the same type from another brand is close enough to list.")
        return 0
    if rows[0][1] < close_min:
        print("No dupe found: nothing cheaper from another brand is close enough.")
        print("For reference, these are the nearest formulas, and they are not dupes:")
    else:
        print(f"Closest {'' if args.all_prices else 'cheaper '}matches (dupe >= {dupe_min}, close match >= {close_min}):")
    for j, s, ratio, basis in rows:
        b = df.iloc[j]
        change = f"{1 - ratio:.0%} cheaper" if ratio < 1 else f"{ratio - 1:.0%} pricier"
        print(f"\n  [{tier(s, args.category)}] similarity {s:.2f}  {b.brand_name} | {b.product_name}")
        print(f"    ${b.price_usd:g} for {b['size']}  ({change} {basis})")
        print(textwrap.fill("    Top of label: " + ", ".join(b.ingredient_list[:6]), 100, subsequent_indent="      "))
    print("\nMatching ingredients is not the same as matching amounts. Check the labels before switching.")
    return 0


def main(argv=None):
    p = argparse.ArgumentParser(prog="dupefinder", description="Find skincare products with near-identical formulas for less.")
    p.add_argument("--data", default=str(RAW_PATH), help="path to Sephora product_info.csv")
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="run the full pipeline")
    r.add_argument("--quick", action="store_true", help="smaller validation samples (faster)")
    r.add_argument("--category", choices=["all", "skincare", "makeup"], default="all")
    r.set_defaults(func=cmd_run)
    f = sub.add_parser("find", help="find cheaper near-identical products")
    f.add_argument("query", nargs="+", help="product id or words from the brand/product name")
    f.add_argument("--top", type=int, default=5)
    f.add_argument("--all-prices", action="store_true", help="also show matches that cost more")
    f.add_argument("--category", choices=["skincare", "makeup"], default="skincare")
    f.set_defaults(func=cmd_find)
    args = p.parse_args(argv)
    return args.func(args) or 0


if __name__ == "__main__":
    sys.exit(main())
