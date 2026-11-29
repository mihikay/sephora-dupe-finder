"""Write a local HTML dashboard (opens in any browser, nothing is deployed)."""
from __future__ import annotations

import html
import json
from pathlib import Path

import pandas as pd

CSS = """
:root{--bg:#fafafa;--card:#fff;--text:#191919;--text2:#666;--line:#e6e6e6;--accent:#257de0;--accent2:#f47230;--chip:#eef5fe}
@media (prefers-color-scheme: dark){:root:not([data-theme="light"]){--bg:#121212;--card:#1d1d1d;--text:#efefef;--text2:#9c9c9c;--line:#333;--accent:#338ced;--accent2:#e76624;--chip:#1b2a3d}}
:root[data-theme="dark"]{--bg:#121212;--card:#1d1d1d;--text:#efefef;--text2:#9c9c9c;--line:#333;--accent:#338ced;--accent2:#e76624;--chip:#1b2a3d}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--text);font:15px/1.5 system-ui,-apple-system,Segoe UI,Roboto,sans-serif}
main{max-width:1100px;margin:0 auto;padding:28px 16px 60px}h1{font-size:28px;margin:0 0 4px}h2{font-size:19px;margin:36px 0 10px}
.sub{color:var(--text2);margin:0 0 22px}.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(190px,1fr));gap:12px}
.tile{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:14px 16px}.tile b{display:block;font-size:26px}
.tile span{color:var(--text2);font-size:13px}.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:16px;margin:12px 0}
img{max-width:100%;height:auto;display:block;margin:auto;background:#fff;border-radius:6px}.grid2{display:grid;grid-template-columns:1fr 1fr;gap:12px}
@media (max-width:760px){.grid2{grid-template-columns:1fr}}input{width:100%;padding:9px 12px;border:1px solid var(--line);border-radius:8px;background:var(--card);color:var(--text);font-size:15px}
.tablewrap{overflow-x:auto}table{border-collapse:collapse;width:100%;font-size:13.5px}th,td{text-align:left;padding:7px 8px;border-bottom:1px solid var(--line);vertical-align:top}
th{color:var(--text2);font-weight:600;cursor:pointer;white-space:nowrap}.chip{display:inline-block;padding:1px 8px;border-radius:999px;background:var(--chip);font-size:12px;white-space:nowrap}
.chip.dupe{background:var(--accent);color:#fff}.muted{color:var(--text2)}.note{font-size:13px;color:var(--text2)}
"""


def _tile(value: str, label: str) -> str:
    return f'<div class="tile"><b>{html.escape(value)}</b><span>{html.escape(label)}</span></div>'


def _rows(dupes: pd.DataFrame, category: str) -> list[dict]:
    rows = []
    for r in dupes.itertuples():
        rows.append({
            "cat": category, "tier": r.tier, "sim": round(r.similarity, 2), "label": r.hand_label, "type": r.product_type,
            "a": f"{r.a_brand} | {r.a_name}", "ap": r.a_price, "b": f"{r.b_brand} | {r.b_name}", "bp": r.b_price,
            "save": None if pd.isna(r.savings_pct) else round(float(r.savings_pct) * 100),
            "basis": r.price_basis, "missing": r.actives_missing,
        })
    return rows


def _popular_table(pop: pd.DataFrame) -> str:
    p = pop[pop.tier == "dupe"].head(25)
    if p.empty:
        return "<p class='muted'>No dupe-tier matches among the 100 most-loved products.</p>"
    trs = "".join(
        f"<tr><td>#{int(r.popularity_rank)}</td><td>{html.escape(r.a_brand)} | {html.escape(r.a_name)}<div class='muted'>${r.a_price:g}</div></td>"
        f"<td>{html.escape(r.b_brand)} | {html.escape(r.b_name)}<div class='muted'>${r.b_price:g}</div></td>"
        f"<td>{r.savings_pct:.0%}<div class='muted'>{html.escape(r.price_basis)}</div></td><td>{r.similarity:.2f}</td>"
        f"<td>{html.escape(r.hand_label or '-')}</td></tr>"
        for r in p.itertuples())
    return ("<div class='tablewrap'><table><thead><tr><th>Love rank</th><th>Popular product</th><th>Cheaper match</th>"
            f"<th>Saving</th><th>Similarity</th><th>Hand label</th></tr></thead><tbody>{trs}</tbody></table></div>")


def _section(cat: str, res: dict) -> str:
    s = res["summary"]
    d, f, svp, fam, pop = s["dupes"], s["funnel"], s["stats"]["similarity_vs_price"], s["families"], s["popular"]
    r2 = {r["model"]: r["cv_r2_mean"] for r in s["stats"]["price_drivers_r2"]}
    prec = d["dupe_tier_precision"]
    tiles = "".join([
        _tile(f"{f['single_clean_formula']:,}", f"{cat} products with one clean ingredient list"),
        _tile(str(d["dupe_tier_pairs"]), f"dupe pairs flagged (similarity ≥ {s['similarity']['dupe_min']})"),
        _tile(f"{prec:.0%}" if prec is not None else "-", f"of {d['labeled_dupe_tier_pairs']} hand-checked flagged pairs were real dupes"),
        _tile(f"{pop['dupe_tier_confirmed']} of 100", "most-loved products with a hand-confirmed cheaper dupe"),
    ])
    fig = f"figures/{cat}"
    extra = f'<div class="card"><img src="{fig}/active_premiums.png" alt="Price premium by active"></div>' if cat == "skincare" else ""
    return f"""
<h2 id="{cat}">{cat.capitalize()}</h2>
<div class="tiles">{tiles}</div>
<div class="card"><img src="{fig}/dupe_savings.png" alt="Dumbbell chart of dupe savings"></div>
<h3>Dupes for the 100 most-loved {cat} products</h3>
<div class="card">{_popular_table(res['popular'])}</div>
<div class="grid2">
<div class="card"><img src="{fig}/similarity_vs_price.png" alt="Similarity vs price gap"><p class="note">Across {svp['n_pairs']:,} same-type pairs from different brands, formula similarity barely tracks price (Spearman ρ = {svp['spearman_rho']:.2f}).</p></div>
<div class="card"><img src="{fig}/price_drivers.png" alt="R squared by model"><p class="note">Brand: R² {r2.get('type + brand', float('nan')):.2f}. Formula: {r2.get('type + formula (ingredients, actives, list length)', float('nan')):.2f}.</p></div>
{extra}
<div class="card"><img src="{fig}/price_by_type.png" alt="Price per 100 mL by product type"></div>
<div class="card"><img src="{fig}/method_comparison.png" alt="Method comparison"></div>
<div class="card"><img src="{fig}/order_test.png" alt="Order test"></div>
</div>
<div class="card"><img src="{fig}/formula_map.png" alt="t-SNE map of formulas"></div>
<p class="note">{fam['cross_brand_same_parent']} of {fam['cross_brand_families']} cross-brand formula families belong to one parent company.</p>
"""


def write_report(results: dict, path: Path):
    rows = []
    for cat, res in results.items():
        rows += _rows(res["dupes"], cat)
    data = json.dumps(rows).replace("</", "<\\/")
    sections = "".join(_section(c, r) for c, r in results.items())
    nav = " · ".join(f'<a href="#{c}">{c.capitalize()}</a>' for c in results)
    html_doc = f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Sephora Dupe Finder</title><style>{CSS} a{{color:var(--accent)}} h3{{font-size:16px;margin:22px 0 6px}}</style></head><body><main>
<h1>Sephora Dupe Finder</h1>
<p class="sub">Which Sephora skincare and makeup products have near-identical ingredient lists at a lower price? Data: Sephora product data (Kaggle, CC BY 4.0), 2023 prices. Jump to: {nav} · <a href="#search">Search</a></p>
{sections}
<h2 id="search">Search every match</h2>
<div class="card">
<input id="q" placeholder="Search a brand, product or type, e.g. mascara, kiehl's, foundation">
<p class="note">"Dupe" and "close match" cut-offs differ by category (makeup bases are more standardised, so makeup needs a higher score). Hand label shows pairs checked by reading both ingredient lists.</p>
<div class="tablewrap"><table id="t"><thead><tr><th data-k="cat">Category</th><th data-k="tier">Tier</th><th data-k="sim">Similarity</th><th data-k="a">Pricier product</th><th data-k="ap">$</th><th data-k="b">Cheaper product</th><th data-k="bp">$</th><th data-k="save">Saving</th><th data-k="label">Hand label</th><th data-k="missing">Actives missing</th></tr></thead><tbody></tbody></table></div>
</div>
<p class="note">Big caveat: matching ingredients is not the same as matching amounts. Labels list ingredients from most to least but give no percentages, and below about 1% the order is free. Sunscreen labels often list inactive ingredients alphabetically. In makeup, colour additives are left out because they change with the shade, so a dupe means the same base formula, not the same shade.</p>
</main>
<script>
const rows={data};let key="sim",dir=-1;const tb=document.querySelector("#t tbody");
function esc(s){{return String(s??"").replace(/[&<>"]/g,c=>({{"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}}[c]))}}
function draw(){{const q=document.getElementById("q").value.toLowerCase();
const r=rows.filter(x=>!q||(x.a+" "+x.b+" "+x.type+" "+x.cat).toLowerCase().includes(q)).sort((a,b)=>((a[key]??-1)>(b[key]??-1)?1:-1)*dir).slice(0,400);
tb.innerHTML=r.map(x=>`<tr><td>${{esc(x.cat)}}</td><td><span class="chip ${{x.tier==="dupe"?"dupe":""}}">${{esc(x.tier)}}</span></td><td>${{x.sim.toFixed(2)}}</td><td>${{esc(x.a)}}</td><td>${{x.ap}}</td><td>${{esc(x.b)}}</td><td>${{x.bp}}</td><td>${{x.save==null?"":x.save+"%"}}<div class="muted">${{esc(x.basis)}}</div></td><td>${{esc(x.label)}}</td><td>${{esc(x.missing)}}</td></tr>`).join("")}}
document.getElementById("q").addEventListener("input",draw);
document.querySelectorAll("#t th").forEach(th=>th.addEventListener("click",()=>{{const k=th.dataset.k;dir=(key===k)?-dir:-1;key=k;draw()}}));draw();
</script></body></html>"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(html_doc, encoding="utf-8")
