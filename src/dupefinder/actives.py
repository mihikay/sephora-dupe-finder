"""Key active ingredients: the ones that decide what a product actually does.

A cheaper product is only a dupe if it keeps the pricier product's actives.
Acids are also used in tiny amounts to adjust pH, so an acid only counts as
an active when it sits in the top 10 of the label. Everything else counts
wherever it appears.
"""
from __future__ import annotations

import re

ACTIVES = {
    # retinoids
    "retinol": "retinoid", "retinal": "retinoid", "retinaldehyde": "retinoid",
    "hydroxypinacolone retinoate": "retinoid", "retinyl palmitate": "retinoid",
    "retinyl retinoate": "retinoid", "retinyl propionate": "retinoid", "adapalene": "retinoid",
    "bakuchiol": "bakuchiol",
    # vitamin c
    "ascorbic acid": "vitamin c", "sodium ascorbyl phosphate": "vitamin c",
    "magnesium ascorbyl phosphate": "vitamin c", "ascorbyl glucoside": "vitamin c",
    "3-o-ethyl ascorbic acid": "vitamin c", "ethyl ascorbic acid": "vitamin c",
    "tetrahexyldecyl ascorbate": "vitamin c", "ascorbyl tetraisopalmitate": "vitamin c",
    # brightening
    "niacinamide": "niacinamide", "tranexamic acid": "tranexamic acid", "alpha-arbutin": "arbutin",
    "arbutin": "arbutin", "kojic acid": "kojic acid", "azelaic acid": "azelaic acid",
    "potassium azeloyl diglycinate": "azelaic acid",
    # exfoliating acids (top 10 only, see ACID_TOP_N)
    "glycolic acid": "aha", "lactic acid": "aha", "mandelic acid": "aha", "malic acid": "aha",
    "tartaric acid": "aha", "salicylic acid": "bha", "gluconolactone": "pha", "lactobionic acid": "pha",
    # acne
    "benzoyl peroxide": "benzoyl peroxide", "sulfur": "sulfur",
    # sunscreen filters
    "zinc oxide": "zinc oxide", "titanium dioxide": "titanium dioxide", "avobenzone": "avobenzone",
    "butyl methoxydibenzoylmethane": "avobenzone", "homosalate": "homosalate",
    "octisalate": "octisalate", "ethylhexyl salicylate": "octisalate", "octocrylene": "octocrylene",
    "octinoxate": "octinoxate", "ethylhexyl methoxycinnamate": "octinoxate", "oxybenzone": "oxybenzone",
    # barrier and hydration
    "ceramide np": "ceramides", "ceramide ap": "ceramides", "ceramide eop": "ceramides",
    "ceramide ns": "ceramides", "ceramide ng": "ceramides", "urea": "urea",
    # other
    "caffeine": "caffeine", "dihydroxyacetone": "self-tan (dha)", "erythrulose": "self-tan (dha)",
    "ferulic acid": "ferulic acid", "resveratrol": "resveratrol", "hydroquinone": "hydroquinone",
}
ACID_CLASSES = {"aha", "bha", "pha"}
ACID_TOP_N = 10
PEPTIDE = re.compile(r"peptide|copper tripeptide")


def active_classes(lst: list[str]) -> set[str]:
    """Return the set of active classes a product contains."""
    found = set()
    for rank, name in enumerate(lst, start=1):
        cls = ACTIVES.get(name)
        if cls is None and PEPTIDE.search(name):
            cls = "peptides"
        if cls is None:
            continue
        if cls in ACID_CLASSES and rank > ACID_TOP_N:
            continue
        found.add(cls)
    # Titanium dioxide is also a common whitening pigment; only call it a
    # sunscreen filter when another filter or zinc oxide is present.
    if "titanium dioxide" in found and not (found & {"zinc oxide", "avobenzone", "homosalate", "octisalate",
                                                     "octocrylene", "octinoxate", "oxybenzone"}):
        found.discard("titanium dioxide")
    return found


def actives_kept(expensive: list[str], cheaper: list[str]) -> tuple[float, set[str]]:
    """Share of the pricier product's active classes the cheaper one also has,
    plus the set of missing ones. Returns 1.0 when the pricier one has none."""
    a = active_classes(expensive)
    if not a:
        return 1.0, set()
    b_all = set()
    # For the cheaper product, any position counts (it just has to contain it).
    for name in cheaper:
        cls = ACTIVES.get(name) or ("peptides" if PEPTIDE.search(name) else None)
        if cls:
            b_all.add(cls)
    missing = a - b_all
    return 1 - len(missing) / len(a), missing
