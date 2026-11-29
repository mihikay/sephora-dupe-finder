# Sephora Dupe Finder

When one serum costs $65 and another costs $29, are you paying for the formula or for the name on the bottle? I compared the ingredient lists of 3,867 Sephora skincare and makeup products to find out.

A lot of the time, it's the name. This project finds **dupes** (a product from another brand with a near-identical formula that costs less), checks them by hand, and shows how much you'd save by switching.

## Why I built this

Skincare and makeup are part of my everyday life. Sometimes luxury brands put a huge price tag on the same formula another company sells for a fraction of the price, and I'd love for makeup and skincare to be accessible to everybody.

## What I found

### Skincare: dupes are rare, and they stay in the family

Out of about 230,000 pairs of same-type skincare products from different brands, the tool flagged 12 as dupes. Every one was checked by reading both labels, and 11 held up. Switching saves a median of 41%, and up to 70%.

The twist is who makes them. 7 of those 11 dupes are two brands owned by the same company. Kiehl's Clearly Corrective serum is $65 and IT Cosmetics Bye Bye Dark Spots is $29. Both are 30 mL, both share the same base and key actives, and both are owned by L'Oréal. They're sister brands that sit on different shelves.

Interestingly, the most famous products aren't where the deals are. None of the 100 most-loved skincare products at Sephora has a dupe.

![Hand-checked skincare dupes: price per 100 mL](reports/figures/skincare/dupe_savings.png)

### Makeup: more dupes, and they cross rival companies

Makeup tells a different story. 12 of the 100 most-loved makeup products have a cheaper dupe that held up when checked by hand, with a median saving of 32%. Too Faced Better Than Sex mascara matches stila Huge Extreme Lash for 43% less per mL. KVD Tattoo Liner matches Sephora's own Wink-It liner for 44% less.

None of those 12 pairs share a parent company. My guess is that rival brands buy from the same contract manufacturers, but this data can't prove that, so it stays a guess.

![Hand-checked dupes for the most-loved makeup](reports/figures/makeup/dupe_savings.png)

### Price follows the brand, not the bottle

To test this beyond a few examples, I trained models to predict skincare price per mL, scored with 5-fold cross-validated R² (the share of price differences a model explains on products it hasn't seen). Product type alone explains 55%. Adding the full ingredient list gets to 75%. Adding only the brand name gets to 80%. In other words, the brand says more about the price than the ingredient list does.

Even pairs that score as dupes differ by a median of 2.1x in price per unit. Across 191,394 priced skincare pairs, formula similarity and price gap barely move together (Spearman ρ = -0.05, a rank correlation where 0 means no link).

For shoppers, that turns "is this a dupe?" from a guess into a quick check. For a retailer, the same matching could power a "similar formula, lower price" feature, or show where the shelf carries the same product twice under two names.

## How it works

**Cleaning the labels was half the project.** The source split ingredient lists at line breaks, sometimes mid-word ("Pentylene" | "Glycol"), and wrote water as "Aqua/Water/Eau", "Water\\Aqua\\Eau" and a few other ways. I only repair a name when the fix turns a rare name into one that's common across the catalog, so the cleaner can't invent ingredients. Makeup needed two more rules. Pigments are dropped because they change with every shade, and shade lists that share one base are merged into one product.

**Order matters.** An ingredient list is like a recipe written from most to least, so the first few lines are most of the bowl. Most similarity measures ignore that. Mine weights each ingredient by its position and by how rare it is (water and glycerin are in everything, so they count less). It then compares two products with a weighted Jaccard score (the share of weighted ingredients they have in common), where 1.0 means identical and 0 means nothing shared.

I chose this over plain Jaccard and TF-IDF (two standard text measures that ignore order) because of one test. Shuffle a product's ingredient list and those methods still call it a perfect 1.0 match, even though it's a completely different recipe. Mine scores it about 0.45.

**Dupe or not.** A dupe has to be the same type of product from a different brand. In skincare it needs a score of 0.45 or more. Makeup bases are more alike to begin with (most mascaras share one wax system), so makeup has to clear 0.55. Pairs just under the line are "close matches", which means read both labels before switching. Prices are compared per mL or per gram, not by sticker price, because a 30 mL bottle and a 50 mL bottle aren't the same deal. The tool also warns you when the cheaper product is missing a key active, like a retinoid, vitamin C or an SPF filter.

Every cleaning count and all the stats are in [docs/METHODS.md](docs/METHODS.md).

## How I checked it

A dupe finder is only helpful if its matches are right, so I checked them three ways.

**By hand.** 127 pairs were labeled dupe, similar or different by reading both labels against a written rule. In skincare that covers every pair the tool calls a dupe, so "11 of 12" is a full count, not an estimate. In makeup it's a sample: 32 of 36 checked dupe calls held up (89%, with a 95% range of 75% to 96%). Every label and the reason for it is in [`data/labels/`](data/labels/), so anyone who sees a pair differently can look at exactly why it was labeled that way.

**Against other methods.** On those labels, I measured how often each method ranks a real dupe above a non-dupe, using ROC AUC (0.5 is a coin flip, 1.0 is perfect). The order-aware score gets 0.90 in both categories, while plain Jaccard gets 0.70 in skincare. One caveat: the labels came from reading the top of each list, so they share the idea that order matters.

![Method comparison](reports/figures/skincare/method_comparison.png)

**With fake products.** I made a slightly scrambled copy of 500 products, and the tool picked out the original as the top match 999 times out of 1,000.

## Limits

- **Same ingredients don't mean same amounts.** Labels don't give percentages, and below about 1% the order is free. A dupe here means "very likely the same kind of formula," not "proven identical."
- **Sunscreen labels often list inactive ingredients alphabetically**, which hides their real order. Treat sunscreen matches as close matches.
- **A makeup dupe means the same base, not the same shade**, because pigments are left out.
- **Sephora only, March 2023 prices.** I wanted Ulta, since it carries drugstore brands like CeraVe, but its terms of use ban collecting listings and prices, and I couldn't find a licensed dataset. A licensed drugstore source is the first thing I'd add.
- **One reviewer.** The hand labels are one person's judgment calls. A second reviewer and an agreement score would make the precision numbers stronger.
- **One makeup listing looks wrong.** A YSL lipstick and a Dior lip gloss have identical ingredient lists, which is almost certainly a data error. It's labeled "suspect" and counted as a miss.

## Try it

Everything runs on your own computer. Nothing is deployed and no paid APIs are used.

```bash
pip install -r requirements.txt
python scripts/get_data.py                     # downloads the data and checks its SHA-256 hash
PYTHONPATH=src python -m dupefinder run        # about 2 minutes: cleans, scores, checks, writes everything
PYTHONPATH=src python -m dupefinder find "kiehl's clearly corrective"
PYTHONPATH=src python -m dupefinder find "better than sex" --category makeup
python -m pytest -q tests                      # 20 tests
```

```
Kiehl's Since 1851 | Clearly Corrective Dark Spot Correcting Serum
  $65 for 1 oz/ 30 mL   type: serum

  [dupe] similarity 0.61  IT Cosmetics | Bye Bye Dark Spots 4% Niacinamide Serum
    $29 for 1 oz/ 30 mL  (55% cheaper per ml)
```

## Files

- `reports/dashboard.html`: a dashboard you open in any browser, with a searchable table of every match
- `data/processed/tableau/`: both categories in three tidy CSVs, ready for Tableau or Power BI: products, dupe pairs (with unit prices for both sides) and ingredients by label position
- `data/processed/<category>/`: per-category outputs, including every dupe pair and the numbers behind this README
- `data/labels/`: the hand-checked pairs, with a reason for each
- `docs/METHODS.md`: every cleaning step, model and stat
- `src/dupefinder/`: the code, with `clean.py`, `similarity.py`, `dupes.py` and `analysis.py` doing most of the work

## Built with

- **Python, pandas and regex** to clean messy, inconsistent ingredient text
- **SciPy sparse matrices** so all 2,057 × 2,057 skincare pairs score in about a second
- **scikit-learn** for the TF-IDF baseline, a t-SNE map of every formula, and Ridge regression, which handles thousands of ingredient columns without memorizing the training data
- **statsmodels** for the price-premium regressions, with a correction for testing many ingredients at once
- **matplotlib** for the charts and **pytest** for the tests

## Data and license

Data: [Sephora Products and Skincare Reviews](https://www.kaggle.com/datasets/nadyinky/sephora-products-and-skincare-reviews) by Nady Inky on Kaggle, licensed [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) and collected in March 2023. I use `product_info.csv` only. The cleaned files in `data/processed/` are derived from it and shared under the same license. Brand and product names belong to their owners. The code is MIT licensed.

Built by Mihika Yadav. I'd love to hear your questions, or a dupe I missed! Find me on [LinkedIn](https://www.linkedin.com/in/mihikayadav/).
