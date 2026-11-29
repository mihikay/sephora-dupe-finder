import numpy as np

from dupefinder.actives import active_classes, actives_kept
from dupefinder.load import parse_size_ml
from dupefinder.similarity import FormulaIndex, jaccard

A = ["water", "glycerin", "niacinamide", "squalane", "phenoxyethanol"]
CATALOG = [A, ["water", "dimethicone", "retinol"], ["aloe barbadensis leaf juice", "xanthan gum"],
           ["water", "butylene glycol", "salicylic acid", "glycerin"]]


def test_identical_is_one_and_disjoint_is_zero():
    idx = FormulaIndex(CATALOG, alpha=0.75)
    S = idx.similarity_matrix()
    assert np.allclose(np.diag(S), 1.0)
    assert S[0, 2] == 0.0
    assert np.allclose(S, S.T)


def test_order_matters_only_when_alpha_above_zero():
    reversed_a = list(reversed(A))
    idx0 = FormulaIndex(CATALOG, alpha=0.0)
    idx1 = FormulaIndex(CATALOG, alpha=0.75)
    assert np.isclose(idx0.query([reversed_a])[0, 0], 1.0)
    assert idx1.query([reversed_a])[0, 0] < 0.8


def test_jaccard_is_order_blind():
    vocab = FormulaIndex(CATALOG).vocab
    assert np.isclose(jaccard([list(reversed(A))], [A], vocab)[0, 0], 1.0)


def test_actives_rules():
    # Acids only count in the top 10 (low down they are pH adjusters).
    low_acid = ["water"] * 0 + [f"x{i}" for i in range(12)] + ["lactic acid"]
    assert "aha" not in active_classes(low_acid)
    assert "aha" in active_classes(["water", "glycolic acid"])
    # Titanium dioxide alone is a pigment, not a sunscreen filter.
    assert "titanium dioxide" not in active_classes(["water", "titanium dioxide"])
    assert "peptides" in active_classes(["water", "palmitoyl tripeptide-1"])
    kept, missing = actives_kept(["water", "retinol", "niacinamide"], ["water", "niacinamide"])
    assert kept == 0.5 and missing == {"retinoid"}


def test_size_parsing():
    assert parse_size_ml("1.7 oz/ 50 mL") == (50.0, "ml")
    assert parse_size_ml("0.5 oz / 15 mL") == (15.0, "ml")
    assert parse_size_ml("0.3 oz/ 10g") == (10.0, "g")
    assert parse_size_ml("1 oz") == (28.3, "g")
    assert parse_size_ml("60 Capsules") == (None, None)
    assert parse_size_ml(None) == (None, None)
