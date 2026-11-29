"""Static charts for the README and report (matplotlib, light theme)."""
from __future__ import annotations

from pathlib import Path

import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
GRAY, LIGHT_GRAY, TEXT, TEXT2 = "#9c9c9c", "#d9d9d9", "#191919", "#666666"

plt.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
    "axes.edgecolor": LIGHT_GRAY, "axes.linewidth": 0.8, "axes.labelcolor": TEXT2,
    "xtick.color": TEXT2, "ytick.color": TEXT2, "text.color": TEXT, "font.size": 10.5,
    "axes.titlesize": 13, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": "#efefef", "grid.linewidth": 0.8, "axes.axisbelow": True,
})


def _save(fig, path: Path):
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def short(name: str, n: int = 38) -> str:
    return name if len(name) <= n else name[: n - 1].rstrip() + "…"


def savings_chart(d: pd.DataFrame, df: pd.DataFrame, path: Path,
                  title: str = "Hand-checked dupes: price per 100 mL, pricier product vs. its dupe"):
    """Dumbbell: price per 100 mL of the pricier product vs its dupe.
    `d` is already filtered to the pairs to show; pairs priced per mL or per gram are drawn
    (sticker-price pairs have no comparable unit price, so they are left out)."""
    d = d[d.price_basis.isin(["per ml", "per g"])].sort_values("savings_pct")
    has_g = (d.price_basis == "per g").any()
    a_ppu = df.price_per_unit.to_numpy()[d.a_idx] * 100
    b_ppu = df.price_per_unit.to_numpy()[d.b_idx] * 100
    labels = [f"{r.a_brand}: {short(r.a_name, 44)}\n→ {r.b_brand}: {short(r.b_name, 44)}" for r in d.itertuples()]
    fig, ax = plt.subplots(figsize=(11, 0.7 * len(d) + 1.5))
    y = np.arange(len(d))
    ax.hlines(y, b_ppu, a_ppu, color=LIGHT_GRAY, lw=2, zorder=1)
    ax.scatter(a_ppu, y, s=64, color=ORANGE, zorder=3, label="Pricier product", edgecolor="white", lw=2)
    ax.scatter(b_ppu, y, s=64, color=BLUE, zorder=3, label="Its dupe", edgecolor="white", lw=2)
    for yi, a, b, s, basis in zip(y, a_ppu, b_ppu, d.savings_pct, d.price_basis):
        unit = " (per g)" if has_g and basis == "per g" else ""
        ax.text(max(a, b) * 1.04, yi, f"save {s:.0%}{unit}", va="center", fontsize=9.5, color=TEXT)
    ax.set_yticks(y, labels, fontsize=8.5)
    ax.set_xscale("log")
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"${v:,.0f}"))
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    lo, hi = min(b_ppu.min(), a_ppu.min()), max(b_ppu.max(), a_ppu.max())
    ax.set_xticks([t for t in (5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000) if lo / 1.3 <= t <= hi * 1.5])
    ax.set_xlabel("Price per 100 mL or 100 g (log scale)" if has_g else "Price per 100 mL (log scale)")
    ax.set_title(title)
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower right", frameon=False)
    ax.set_xlim(right=ax.get_xlim()[1] * 1.6)
    _save(fig, path)


def method_comparison_chart(auc: pd.DataFrame, path: Path):
    d = auc.sort_values("auc_dupe_vs_rest")
    colors = [BLUE if m.startswith("weighted jaccard, alpha=0.75") else GRAY for m in d.method]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.barh(d.method, d.auc_dupe_vs_rest, color=colors, height=0.6)
    for i, v in enumerate(d.auc_dupe_vs_rest):
        ax.text(v + 0.005, i, f"{v:.2f}", va="center", fontsize=9)
    ax.set_xlim(0.5, 1.0)
    ax.set_xlabel("ROC AUC on hand-labeled pairs (1.0 = perfect ranking)")
    ax.set_title("Paying attention to label order finds dupes better")
    ax.grid(axis="y", visible=False)
    _save(fig, path)


def order_test_chart(val: pd.DataFrame, path: Path):
    d = val[val.method.str.startswith("weighted jaccard, alpha=") & ~val.method.str.contains("no idf")].copy()
    d["alpha"] = d.method.str.extract(r"alpha=([\d.]+)").astype(float)
    d = d.sort_values("alpha")
    fig, ax = plt.subplots(figsize=(7.5, 4))
    ax.plot(d.alpha, d.noisy_copy_mean_score, color=BLUE, lw=2, marker="o", ms=7, label="Noisy copy (same recipe, small label changes)")
    ax.plot(d.alpha, d.shuffled_copy_mean_score, color=ORANGE, lw=2, marker="o", ms=7, label="Shuffled copy (same names, scrambled order)")
    ax.axvline(0.75, color=LIGHT_GRAY, lw=1)
    ax.text(0.77, 0.08, "chosen: 0.75", color=TEXT2, fontsize=9)
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("How much the top of the label counts (alpha; 0 = order ignored)")
    ax.set_ylabel("Similarity to the original")
    ax.set_title("A scrambled recipe should not look like a match")
    ax.legend(frameon=False, loc="lower left", fontsize=9)
    _save(fig, path)


def drivers_chart(r2: pd.DataFrame, path: Path, title: str = "Brand explains price better than the formula does"):
    fig, ax = plt.subplots(figsize=(8, 3.4))
    d = r2.iloc[::-1]
    colors = [LIGHT_GRAY, BLUE, ORANGE, GRAY][::-1]
    ax.barh(d.model, d.cv_r2_mean, xerr=d.cv_r2_sd, color=colors, height=0.6, error_kw={"ecolor": TEXT2, "lw": 1})
    for i, (v, sd) in enumerate(zip(d.cv_r2_mean, d.cv_r2_sd)):
        ax.text(v + sd + 0.015, i, f"{v:.2f}", va="center", fontsize=9.5)
    ax.set_xlim(0, 1)
    ax.set_xlabel("Cross-validated R² for log price per mL (higher = explains more)")
    ax.set_title(title)
    ax.grid(axis="y", visible=False)
    _save(fig, path)


def similarity_vs_price_chart(df: pd.DataFrame, S: np.ndarray, path: Path, dupe_min: float = 0.45,
                              title: str = "Near-identical formulas still differ in price by about 2×", seed: int = 0):
    ok = np.flatnonzero(df.price_per_unit.notna().to_numpy() & ~df.product_type.isin(["mini", "other"]).to_numpy())
    sub = df.iloc[ok]
    logp = np.log10(sub.price_per_unit.to_numpy())
    t, u, b = sub.product_type.to_numpy(), sub.size_unit.to_numpy(), sub.brand_name.to_numpy()
    iu, ju = np.triu_indices(len(ok), k=1)
    m = (t[iu] == t[ju]) & (u[iu] == u[ju]) & (b[iu] != b[ju])
    iu, ju = iu[m], ju[m]
    sim = S[np.ix_(ok, ok)][iu, ju]
    ratio = 10 ** np.abs(logp[iu] - logp[ju])
    rng = np.random.default_rng(seed)
    low = np.flatnonzero(sim < dupe_min - 0.1)
    show = np.concatenate([rng.choice(low, size=min(6000, len(low)), replace=False), np.flatnonzero(sim >= dupe_min - 0.1)])
    fig, ax = plt.subplots(figsize=(8, 4.4))
    hi = sim[show] >= dupe_min
    ax.scatter(sim[show][~hi], ratio[show][~hi], s=8, color=GRAY, alpha=0.35, lw=0, label="Pairs of different products (sample)")
    ax.scatter(sim[show][hi], ratio[show][hi], s=44, color=BLUE, edgecolor="white", lw=1.5, label=f"Dupe-level pairs (similarity ≥ {dupe_min})")
    ax.set_yscale("log")
    ax.set_yticks([1, 2, 5, 10, 20, 50, 100], ["1×", "2×", "5×", "10×", "20×", "50×", "100×"])
    ax.minorticks_off()
    ax.set_xlabel("Formula similarity (order-aware)")
    ax.set_ylabel("Price gap per unit (pricier ÷ cheaper)")
    ax.set_title(title)
    ax.legend(frameon=False, loc="upper right", fontsize=9)
    _save(fig, path)


def formula_map_chart(df: pd.DataFrame, S: np.ndarray, dupes: pd.DataFrame, path: Path, seed: int = 0,
                      title: str = "Map of 2,000+ skincare formulas (t-SNE): close dots have similar labels"):
    from sklearn.manifold import TSNE

    D = np.clip(1 - S, 0, 1)
    np.fill_diagonal(D, 0)
    xy = TSNE(n_components=2, metric="precomputed", init="random", random_state=seed, perplexity=30).fit_transform(D)
    top3 = df.product_type[~df.product_type.isin(["mini", "other"])].value_counts().index[:3]
    colors = dict(zip(top3, [BLUE, ORANGE, AQUA]))
    fig, ax = plt.subplots(figsize=(8.5, 6.4))
    other = ~df.product_type.isin(colors)
    ax.scatter(xy[other, 0], xy[other, 1], s=7, color=LIGHT_GRAY, lw=0, label="Other product types")
    for typ, c in colors.items():
        m = (df.product_type == typ).to_numpy()
        ax.scatter(xy[m, 0], xy[m, 1], s=9, color=c, lw=0, alpha=0.8, label=typ.capitalize() + ("" if typ.endswith("s") else "s"))
    d = dupes[dupes.tier == "dupe"]
    for r in d.itertuples():
        ax.plot(xy[[r.a_idx, r.b_idx], 0], xy[[r.a_idx, r.b_idx], 1], color=TEXT, lw=1)
        ax.scatter(xy[[r.a_idx, r.b_idx], 0], xy[[r.a_idx, r.b_idx], 1], s=26, facecolor="white", edgecolor=TEXT, lw=1.2, zorder=4)
    ax.scatter([], [], s=26, facecolor="white", edgecolor=TEXT, label="Dupe pair (linked)")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title(title)
    ax.legend(frameon=False, loc="lower left", fontsize=9, markerscale=2)
    _save(fig, path)
    return xy


def premiums_chart(prem: pd.DataFrame, path: Path):
    d = prem.sort_values("premium_pct")
    fig, ax = plt.subplots(figsize=(8, 0.34 * len(d) + 1.4))
    y = np.arange(len(d))
    sig = (d.p_holm < 0.05).to_numpy()
    ax.hlines(y, d.ci_low_pct, d.ci_high_pct, color=LIGHT_GRAY, lw=2)
    ax.scatter(d.premium_pct[~sig], y[~sig], s=36, color=GRAY, zorder=3, label="Not significant after Holm correction")
    ax.scatter(d.premium_pct[sig], y[sig], s=48, color=BLUE, zorder=3, label="Significant (Holm p < 0.05)")
    ax.axvline(0, color=TEXT2, lw=0.8)
    ax.set_yticks(y, [f"{a} (n={n})" for a, n in zip(d.active, d.n_products)], fontsize=9)
    ax.set_xlabel("Price per mL vs. same product type without it (%, 95% CI)")
    ax.set_title("Which actives come with a price premium?")
    ax.grid(axis="y", visible=False)
    ax.legend(frameon=False, loc="lower right", fontsize=8.5)
    _save(fig, path)


def price_by_type_chart(df: pd.DataFrame, path: Path, title: str | None = None):
    d = df[(df.size_unit == "ml") & df.price_per_unit.notna() & ~df.product_type.isin(["mini", "other"])].copy()
    d["p100"] = d.price_per_unit * 100
    counts = d.product_type.value_counts()
    d = d[d.product_type.isin(counts[counts >= 10].index)]
    order = d.groupby("product_type").p100.median().sort_values().index.tolist()
    fig, ax = plt.subplots(figsize=(8, 4.6))
    data = [d.loc[d.product_type == t, "p100"] for t in order]
    bp = ax.boxplot(data, vert=False, widths=0.55, patch_artist=True, showfliers=False,
                    medianprops={"color": TEXT, "lw": 1.5}, whiskerprops={"color": GRAY}, capprops={"color": GRAY})
    for b in bp["boxes"]:
        b.set(facecolor="#cce3fd", edgecolor=BLUE)
    ax.set_yticks(range(1, len(order) + 1), [f"{t} (n={len(x)})" for t, x in zip(order, data)])
    ax.set_xscale("log")
    lo, hi = ax.get_xlim()
    ticks = [t for t in (1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10000) if lo <= t <= hi]
    ax.xaxis.set_major_locator(matplotlib.ticker.FixedLocator(ticks))
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"${v:,.0f}"))
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xlabel("Price per 100 mL (log scale; boxes = middle 50%)")
    ax.set_title(title or f"{order[-1].capitalize()} costs the most per mL, {order[0]} the least")
    ax.grid(axis="y", visible=False)
    _save(fig, path)
