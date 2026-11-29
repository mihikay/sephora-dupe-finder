from dupefinder.clean import corpus_repair, normalize_name, parse_ingredients, split_top_level


def test_line_breaks_are_rejoined():
    raw = "['Water, Glycerin, Pentylene', 'Glycol, Niacinamide.']"
    lst, info = parse_ingredients(raw)
    assert lst == ["water", "glycerin", "pentylene glycol", "niacinamide"]
    assert info["status"] == "ok"


def test_kits_are_flagged():
    raw = "['Cleanser:', 'Water, Glycerin, Coco-Glucoside', 'Cream:', 'Water, Squalane, Glycerin']"
    _, info = parse_ingredients(raw)
    assert info["status"] == "multi_formula"
    assert info["headers"] == ["Cleanser", "Cream"]


def test_marketing_claims_removed():
    raw = "['Vitamin C: brightens and evens skin tone.', 'Water, Ascorbic Acid, Glycerin']"
    lst, info = parse_ingredients(raw)
    assert lst == ["water", "ascorbic acid", "glycerin"]
    assert len(info["claims"]) == 1


def test_commas_inside_names_and_brackets_kept():
    assert split_top_level("Water (Aqua, Eau), 1,2-Hexanediol, Glycerin") == ["Water (Aqua, Eau)", " 1,2-Hexanediol", " Glycerin"]


def test_normalize_names():
    assert normalize_name("Aqua/Water/Eau") == "water"
    assert normalize_name("Water\\Aqua\\Eau") == "water"
    assert normalize_name("Rosa Canina (Rose Hip) Seed Oil") == "rosa canina seed oil"
    assert normalize_name("Zinc Oxide 20% Sunscreen") == "zinc oxide"
    assert normalize_name("Vitamin E (Tocopherol)") == "tocopherol"
    assert normalize_name("CI 77891/Titanium Dioxide") == "titanium dioxide"
    assert normalize_name("Phenoxyethanol <ILN41968>") == "phenoxyethanol"
    assert normalize_name("Fragrance (Parfum)") == "fragrance"


def test_may_contain_section_dropped():
    lst, _ = parse_ingredients("['Water, Glycerin, Mica. May Contain: CI 77491, CI 77492']")
    assert lst == ["water", "glycerin", "mica"]


def test_duplicates_keep_first_position():
    lst, _ = parse_ingredients("['Water, Glycerin, Aqua, Squalane']")
    assert lst == ["water", "glycerin", "squalane"]


def test_corpus_repair_rules():
    common = [["water", "peg-8 stearate", "cetyl alcohol", "glycerin"]] * 3
    lists = common + [
        ["water", "peg-8", "stearate", "glycerin"],            # comma inside a name
        ["water", "cetyl alcohol glycerin"],                    # comma dropped between names
        ["water", "coco glucoside"], ["water", "coco-glucoside"], ["water", "coco-glucoside"],  # spelling
    ]
    fixed, stats = corpus_repair(lists)
    assert fixed[3] == ["water", "peg-8 stearate", "glycerin"]
    assert fixed[4] == ["water", "cetyl alcohol", "glycerin"]
    assert fixed[5] == ["water", "coco-glucoside"]
    assert stats["broken_names_rejoined"] == 1


def test_slash_polymers_left_alone():
    poly = "acrylates/c10-30 alkyl acrylate crosspolymer"
    lists = [["water", "acrylates"]] * 3 + [["water", poly]]
    fixed, _ = corpus_repair(lists)
    assert poly in fixed[-1]


def test_size_parsing_skips_typos_and_multi_part_sizes():
    from dupefinder.load import parse_size_ml
    assert parse_size_ml(".5 oz / 15 mL") == (15.0, "ml")          # leading-dot ounces
    assert parse_size_ml("0.012 oz / 0.35 g") == (0.35, "g")
    assert parse_size_ml("1.5 oz/ 60 mL") == (60.0, "ml")          # weight oz next to volume: not compared
    assert parse_size_ml("0.01 oz / 0.034 g") == (None, None)      # ounces and grams disagree 8x: a typo
    assert parse_size_ml("0.1 oz gel/ 0.007 oz pencil/ 2.9 g gel/ 0.2 g pencil") == (None, None)
