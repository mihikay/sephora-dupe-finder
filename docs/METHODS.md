# Methods and details

The [README](../README.md) has the short version. This page has every count, the stats behind each claim, and how to use the output files. Every number here is also in `data/processed/<category>/summary.json`, which the pipeline writes on each run.

## 1. From raw listings to clean formulas

| Step | Skincare | Makeup |
|---|---|---|
| All Sephora products | 8,494 | 8,494 |
| Listings in the category | 2,518 | 2,506 |
| After removing kits, tools, devices, supplements, sets and palettes | 2,158 | 2,054 |
| Have both an ingredient list and a price | 2,106 | 1,982 |
| Lists that hold several formulas (kits, multi-shade sets) dropped | 34 | 164 |
| Lists too short to compare dropped | 15 | 8 |
| Shade lists merged into one base formula | n/a | 53 |
| **Products with one clean formula** | **2,057** | **1,810** |
| Spelling variants merged | 211 | 126 |
| Names broken across lines rejoined | 53 | 36 |
| Glued-together names split | 60 | 51 |
| Sizes parsed, so price per mL or per gram is known | 1,916 | 1,587 |

Repairs are checked against the whole catalog. A fix is made only when it turns a rare name into a common one. For example, "pentylene" + "glycol" are rejoined because "pentylene glycol" appears in many other products.

**Sizes.** Price per unit uses the metric size on the label. When a label gives the same measure twice (fluid ounces and mL, or ounces and grams) and they disagree by more than 2x, the size is treated as a typo and skipped. For example, "0.01 oz / 0.034 g" is off by about 8x and made one eyeliner look 99.7% cheaper than its match. Multi-part sizes ("pencil 0.2 g / gel 2.9 g") are skipped too, and two products more than 20x apart in size are compared by sticker price.

**Makeup rules.** Pigments (CI numbers, iron oxides, lakes and similar) are removed before comparing, because they change with the shade, not the formula. When a listing gives one list per shade, the shades are merged if their bases overlap strongly (set Jaccard of 0.7 or more with the first shade). Otherwise the listing is dropped as a multi-formula product.

## 2. Similarity score

Each ingredient gets a weight of `1 / rank^0.75 × idf`. The rank part reflects that labels go from most to least. The idf part (inverse document frequency) makes ingredients found in nearly everything, like water and glycerin, count less. Two products are compared with a weighted Jaccard score (also called Ruzicka similarity): the sum of the smaller weight for each ingredient divided by the sum of the larger.

The exponent 0.75 was picked by testing values from 0 (order ignored) to 1.5 on the hand labels:

| Method | Skincare AUC | Makeup AUC |
|---|---|---|
| Plain Jaccard (order-blind) | 0.70 | 0.81 |
| TF-IDF cosine (order-blind) | 0.77 | 0.84 |
| Weighted Jaccard, exponent 0.5 | 0.87 | 0.89 |
| **Weighted Jaccard, exponent 0.75 (used)** | **0.90** | **0.90** |
| Weighted Jaccard, exponent 1.0 | 0.89 | 0.91 |

AUC here is the chance that a randomly chosen real dupe scores higher than a randomly chosen non-dupe. One caveat: the hand labels were made by reading the top of each list, so they share the idea that order matters.

## 3. Dupe tiers and hand labels

| | Skincare | Makeup |
|---|---|---|
| Cross-brand, same-type pairs compared | 229,966 | 74,033 |
| "Dupe" cut-off / "close match" cut-off | 0.45 / 0.35 | 0.55 / 0.45 |
| Pairs flagged as dupes | 12 | 175 |
| Flagged dupes that were hand-checked | 12 (all) | 36 (sample) |
| Confirmed as dupes | 11 (92%, 95% range 65% to 99%) | 32 (89%, 95% range 75% to 96%) |
| Close matches hand-checked / confirmed | 19 / 6 | 8 / 3 |
| Median saving, confirmed dupes | 41% | 29% |

The 95% ranges are Wilson intervals. Makeup hand labels come from two sets: the matches for the 100 most-loved products, and a random sample of other pairs. Labels and a one-line reason for each are in `data/labels/hand_labels.csv` and `data/labels/hand_labels_makeup.csv`.

The written rule for a "dupe" label: the same product type, mostly the same top ingredients in about the same order, and the same main actives. "Similar" means the same kind of formula with a meaningful difference. "Suspect" marks a pair that looks like a listing error.

## 4. Stats

- **Similarity vs. price.** Spearman rank correlation between similarity and the price gap per unit, with a permutation test that shuffles prices only within each product type (999 shuffles). Skincare: ρ = -0.05 over 191,394 pairs. Makeup: ρ = -0.15 over 40,856 pairs. Both are statistically different from zero (p of 0.002 or less), but small: similar formulas are only slightly closer in price.
- **What drives price.** Ridge regression on log price per mL (products sold by volume), 5-fold cross-validated R²:

  | Model | Skincare | Makeup |
  |---|---|---|
  | Product type only | 0.55 | 0.67 |
  | Type + formula (ingredients, actives, list length) | 0.75 | 0.69 |
  | Type + brand | 0.80 | 0.73 |
  | Type + brand + formula | 0.83 | 0.74 |

- **Price premium for actives (skincare).** One OLS model of log price per mL on product type plus a flag for each active, with robust (HC3) errors and a Holm correction across the 20 actives tested. After correction, four effects hold: peptides +32% (95% CI 20% to 46%), retinoids +31% (15% to 50%), vitamin C +17% (7% to 28%) and BHA (salicylic acid) -39% (-50% to -26%). The BHA discount is mostly because BHA products tend to be cleansers and spot treatments.
- **Formula families.** Average-linkage hierarchical clustering, cut at the dupe threshold. Skincare has 14 families that span more than one brand, and 9 of them sit under one parent company. Makeup has 81, and 18 do.

## 5. Output files

All in `data/processed/<category>/`, where category is `skincare` or `makeup`.

| File | What's in it |
|---|---|
| `products_clean.csv` | One row per product: price, size, price per 100 mL or g, actives, formula family, map position, cleaned ingredients |
| `ingredients_long.csv` | One row per product and ingredient, with its rank on the label |
| `dupe_pairs.csv` | Every dupe and close match, with saving, hand label, missing actives and parent-company flag |
| `popular_item_dupes.csv` | The best cheaper match for each of the 100 most-loved products |
| `cross_brand_families.csv` | Formula families that span several brands |
| `price_drivers_r2.csv`, `active_premiums.csv` | Model results |
| `validation_*.csv` | Hand-label and synthetic test results |
| `summary.json` | Every number in the README and on this page |

Charts are in `reports/figures/<category>/`, and the dashboard is `reports/dashboard.html`.

`data/processed/tableau/` stacks both categories into three files (`products.csv`, `dupe_pairs.csv`, `ingredients.csv`) with a `category` column, unit prices for both sides of each pair, and the popularity rank. [TABLEAU.md](TABLEAU.md) is a step-by-step build guide.

**Joining the per-category files yourself:** load `products_clean.csv` as the main table and join `ingredients_long.csv` on `product_id`. Join `dupe_pairs.csv` twice, once on `a_id` and once on `b_id`. Good starting views: a scatter of `map_x` and `map_y` colored by `product_type` (the formula map), a bar chart of `savings_pct` by pair, and a filter on `ingredient` to see which products contain it and how high up.

## More charts

| | |
|---|---|
| ![Makeup dupes](../reports/figures/makeup/dupe_savings.png) | ![Skincare similarity vs price](../reports/figures/skincare/similarity_vs_price.png) |
| ![Skincare price drivers](../reports/figures/skincare/price_drivers.png) | ![Active premiums](../reports/figures/skincare/active_premiums.png) |
| ![Method comparison](../reports/figures/skincare/method_comparison.png) | ![Order test](../reports/figures/skincare/order_test.png) |

![Skincare formula map](../reports/figures/skincare/formula_map.png)
