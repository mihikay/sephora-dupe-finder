"""Runs on the real file when it has been downloaded (skipped otherwise)."""
from pathlib import Path

import numpy as np
import pytest

RAW = Path(__file__).resolve().parents[1] / "data/raw/product_info.csv"
pytestmark = pytest.mark.skipif(not RAW.exists(), reason="run scripts/get_data.py first")


@pytest.fixture(scope="module")
def built():
    from dupefinder.pipeline import build

    return build(RAW, "skincare")


def test_funnel_counts(built):
    df, funnel, _ = built
    assert funnel["all_products"] == 8494
    assert funnel["single_clean_formula"] == len(df) == 2057


def test_known_identical_pair(built):
    df, _, S = built
    a = np.flatnonzero((df.brand_name == "The INKEY List") & (df.product_name == "Vitamin C Brightening Cream"))[0]
    b = np.flatnonzero((df.brand_name == "The Ordinary") & (df.product_name == "Vitamin C Suspension 30% in Silicone"))[0]
    assert np.isclose(S[a, b], 1.0)


def test_every_dupe_tier_pair_is_hand_labeled(built):
    import pandas as pd

    from dupefinder.dupes import attach_labels, find_dupes

    df, _, S = built
    labels = pd.read_csv(RAW.parents[1] / "labels/hand_labels.csv")
    d = attach_labels(find_dupes(df, S), labels)
    assert (d[d.tier == "dupe"].hand_label != "").all()


def test_popular_makeup_dupes_are_hand_labeled():
    import pandas as pd

    from dupefinder.dupes import attach_labels, find_dupes, popular_dupes
    from dupefinder.pipeline import build

    df, _, S = build(RAW, "makeup")
    labels = pd.read_csv(RAW.parents[1] / "labels/hand_labels_makeup.csv")
    d = attach_labels(find_dupes(df, S, category="makeup"), labels)
    pop = popular_dupes(df, d)
    assert (pop[pop.tier == "dupe"].hand_label != "").all()


def test_makeup_shades_and_colorants():
    from dupefinder.clean import parse_ingredients

    raw = "['Shade A:', 'Isododecane, Dimethicone, Red 7 Lake, Mica', 'Shade B:', 'Isododecane, Dimethicone, Iron Oxides, Mica']"
    lst, info = parse_ingredients(raw, makeup=True)
    assert info["status"] == "shades_merged"
    assert lst == ["isododecane", "dimethicone", "mica"]
    _, info2 = parse_ingredients(raw)  # skincare rules: kits are not merged
    assert info2["status"] == "multi_formula"
