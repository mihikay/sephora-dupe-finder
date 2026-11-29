# Build the dashboard in Tableau Public

This builds a four-chart dashboard from the files in `data/processed/tableau/`. It takes about 30 to 45 minutes the first time.

**What you'll end up with**

1. Headline numbers (dupes found, hand-checked, median saving)
2. Popular products vs. their dupes (price per 100 mL or g)
3. Median saving by product type
4. A searchable table of every match

A fifth, optional sheet is the formula map.

## 0. Before you start

- Install **Tableau Public** (free, Mac or Windows) from public.tableau.com and make an account.
- Run the pipeline once (`PYTHONPATH=src python -m dupefinder run`), or just use the CSVs already in the repo:

| File | One row per | Use it for |
|---|---|---|
| `dupe_pairs.csv` | dupe or close-match pair | sheets 1 to 4 |
| `products.csv` | product | the formula map |
| `ingredients.csv` | product and ingredient | optional ingredient filter |

Tableau tidies column names when it loads a CSV, so `savings_pct` shows up as **Savings Pct**. Below, column names are written the way Tableau shows them.

## 1. Connect the data

1. Open Tableau Public. Under **Connect**, click **Text file** and pick `data/processed/tableau/dupe_pairs.csv`.
2. On the data screen, check that **Savings Pct**, **Similarity**, **A Price Per 100** and **B Price Per 100** are numbers (#), and that **A Id** and **B Id** are text (Abc). Click the type icon to fix any that aren't.
3. Click **Sheet 1** at the bottom.

## 2. Make three calculated fields

Use **Analysis > Create Calculated Field** for each one:

| Name | Formula | Why |
|---|---|---|
| `Confirmed dupe` | `[Tier] = "dupe" AND [Hand Label] = "dupe"` | Pairs a person checked and agreed with |
| `Saving` | `[Savings Pct]` | Then right-click it > Default Properties > Number Format > Percentage, 0 decimals |
| `Popular product` | `NOT ISNULL([Popularity Rank])` | The match for one of the 100 most-loved products |

## 3. Sheet 1: headline numbers

Name the sheet **Headline**. First make two more calculated fields:

| Name | Formula |
|---|---|
| `Confirmed dupes` | `SUM(IIF([Confirmed dupe], 1, 0))` |
| `Median saving (confirmed)` | `MEDIAN(IF [Confirmed dupe] THEN [Savings Pct] END)` |

Format the second one as a percentage, like Saving.

1. Drag **Tier** to Filters and keep only `dupe`.
2. Drag **Category** to Rows.
3. Drag the count field to Text. It's at the bottom of the Data pane and is named after the file, for example **dupe_pairs.csv (Count)**. This is "dupes found".
4. Drag **Confirmed dupes** and **Median saving (confirmed)** onto the table too. Tableau switches to Measure Names and Measure Values so all three show side by side.

You should see skincare: 12 found, 11 confirmed, 41% median saving. Makeup: 175 found, 32 confirmed, 29%. If yours differ, check the Tier filter. Makeup's 175 is mostly unchecked pairs, so quote the confirmed numbers.

## 4. Sheet 2: popular products vs. their dupes

This is the hero chart. Name the sheet **Popular dupes**.

1. Drag **Popular product** to Filters and keep `True`. Drag **Tier** to Filters and keep `dupe`.
2. Drag **Pair** to Rows.
3. Drag **Measure Values** to Columns. In the Measure Values card, remove everything except **A Price Per 100** and **B Price Per 100** (both Sum).
4. In the Marks card, set the type to **Circle**. Drag **Measure Names** to Color. Make **A Price Per 100** orange (#f47230) and **B Price Per 100** blue (#257de0), and rename them in the legend to "Popular product" and "Its dupe".
5. Right-click the x-axis > **Edit Axis** > tick **Logarithmic**, and title it "Price per 100 mL or 100 g".
6. Sort: right-click **Pair** on Rows > Sort > by field **Saving**, Median, descending.
7. Drag **Saving** to Label so each row shows its percent saved. Drag **Price Basis** to Tooltip.

You should see 11 rows of makeup. One popular match (Urban Decay to tarte) is compared by sticker price only, so it has no unit price and drops out. That's expected.

## 5. Sheet 3: median saving by product type

Name the sheet **Saving by type**.

1. Filter **Tier** to `dupe`.
2. Drag **Product Type** to Rows and **Saving** to Columns, then set Saving to **Median**.
3. Drag **Category** to Color. Use blue for makeup and orange for skincare, or one neutral color if you'd rather the chart stay simple.
4. Drag the count field to Label, so small groups are easy to spot. A median from 2 pairs means less than one from 40.
5. Sort the bars descending.

## 6. Sheet 4: search every match

Name the sheet **All matches**.

1. Drag **Category**, **Tier**, **A Brand**, **A Name**, **B Brand**, **B Name** to Rows, in that order.
2. Drag **Saving** and **Similarity** to Text. Set Similarity to 2 decimals.
3. Drag **Pair** to Filters, choose **Wildcard**, and pick "Contains". Right-click the filter > **Show Filter**. People can now type "mascara" or "kiehl" to search.
4. Right-click **Tier** and **Category** on the Filters shelf > Show Filter.

## 7. Optional sheet: the formula map

1. **Data > New Data Source > Text file > `products.csv`**.
2. Open the **Analysis** menu and untick **Aggregate Measures**.
3. Drag **Map X** to Columns and **Map Y** to Rows. Drag **Category** to Color and **Brand**, **Product Name** and **Price Usd** to Tooltip.
4. Hide both axes (right-click > uncheck Show Header). Their numbers don't mean anything: only distance does. Dots close together have similar labels.

## 8. Put it together

1. Click **New Dashboard** (the icon with four squares at the bottom).
2. Set Size to **Automatic**, or Fixed 1200 × 1000.
3. Drag in the sheets: Headline at the top, Popular dupes below it, then Saving by type and All matches side by side.
4. Click the Category filter on any sheet > **Apply to Worksheets > All Using This Data Source**, so one click filters everything.
5. Add a **Text** object at the top: "Sephora Dupe Finder: which products have near-identical ingredient lists at a lower price? Data: Sephora product data, Kaggle, CC BY 4.0, 2023 prices."
6. Add a small text note at the bottom: "Same ingredients don't mean same amounts. Labels give no percentages."

## 9. Save and share

Tableau Public only saves to your Tableau Public profile online. There's no save-to-computer option. Two things to know:

- **To keep it hidden while you work**, open your workbook on public.tableau.com, go to its settings, and turn off **Show viz on profile**. Anyone with the link can still see it, so don't share the link yet.
- **To show it off**, turn that setting back on, then:
  - Export a picture: **Dashboard > Export Image**. Save it as `reports/figures/tableau_dashboard.png`.
  - Add it to the README under the first chart, with a link to the live version: `[Interactive version on Tableau Public](your link)`.

## What to say if someone asks about it

- "I prepped the data in Python, then built the dashboard in Tableau from three tidy CSVs."
- "The hero chart compares unit prices, not sticker prices, because a 30 mL bottle and a 50 mL bottle aren't the same deal."
- "I used a log scale because prices per 100 mL run from under $10 to over $70,000 for tiny brow pencils."
- "Pairs I couldn't compare per mL or per gram are left off the price chart but stay in the table."
