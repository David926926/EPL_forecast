"""Figures for the match groups (Question 2, step 1) and the shared palette. Run after src.clustering:
python -m src.cluster_figures"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.clustering import SEGMENTS, load, wilson
from src.config import FIGURES, SEGMENTS_PATH, TABLES
from src.features import GAP_COLS

# Reference palette (dataviz skill): categorical slots in fixed order, neutral ink for text.
BLUE, ORANGE, AQUA, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
OUTCOME = {"H": BLUE, "D": ORANGE, "A": AQUA}
SEG_COLOR = {"even": BLUE, "middle": ORANGE, "lopsided": AQUA}
SEG_NAME = {"even": "Even", "middle": "Middle", "lopsided": "Lopsided"}
INK, INK2, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#8a8984", "#e4e3df", "#fcfcfb"
MODEL_COLORS = {"logit": BLUE, "cart": "#7a5af5", "random_forest": ORANGE, "lightgbm": AQUA,
                "xgboost": "#c43e7a", "mlp": YELLOW, "deep_mlp": "#0b0b0b"}
SEQ = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
LABELS = {"abs_gd38_diff": "|38-match goal diff|", "abs_xi_rating_diff": "|XI rating diff|",
          "abs_form_pts_diff": "|form PPG diff|"}
PCT = matplotlib.ticker.PercentFormatter(1, decimals=0)

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "axes.titleweight": "bold",
    "axes.titlesize": 11, "axes.titlelocation": "left", "font.size": 9, "legend.frameon": False,
    "lines.linewidth": 2, "axes.axisbelow": True,
})


def save(fig, name):
    FIGURES.mkdir(exist_ok=True)
    fig.savefig(FIGURES / name, dpi=200, bbox_inches="tight")
    plt.close(fig)


def stacked_outcomes(ax, rows, names):
    left = np.zeros(len(rows))
    for o, lab in [("H", "Home win"), ("D", "Draw"), ("A", "Away win")]:
        ax.barh(names, rows[o], left=left, color=OUTCOME[o], edgecolor=SURFACE, linewidth=2, height=0.62, label=lab)
        for i, (l, v) in enumerate(zip(left, rows[o])):
            ax.text(l + v / 2, i, f"{v:.0%}", ha="center", va="center", fontsize=8, color="white")
        left += rows[o].to_numpy()
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(PCT)
    ax.grid(False)


def fig_draw_vs_gap(d):
    q = pd.qcut(d.abs_gd38_diff, 10)
    g = d.groupby(q, observed=True).agg(n=("y", "size"), k=("y", lambda s: (s == "D").sum()),
                                        mkt=("p_mkt_D", "mean"), mid=("abs_gd38_diff", "median"))
    lo, hi = wilson(g.k.values, g.n.values)
    x = np.arange(len(g))
    fig, ax = plt.subplots(figsize=(7, 3.8))
    ax.axhline((d.y == "D").mean(), color=MUTED, lw=1, ls=(0, (4, 3)))
    ax.text(len(g) - 0.5, (d.y == "D").mean() + 0.004, f"all matches {(d.y == 'D').mean():.1%}",
            ha="right", va="bottom", color=INK2, fontsize=8)
    ax.vlines(x, lo, hi, color=BLUE, lw=1.2, alpha=0.6)
    ax.plot(x, g.k / g.n, "o-", color=BLUE, ms=6, mec=SURFACE, mew=1.5, label="Actual draw rate (95% CI)")
    ax.plot(x, g.mkt, "s--", color=ORANGE, ms=6, mec=SURFACE, mew=1.5, lw=1.6, label="Market implied P(draw)")
    ax.set_xticks(x, [f"{m:.2f}" for m in g.mid])
    ax.set_xlabel("|38-match goal-difference gap| decile (median, goals per match), closest → widest")
    ax.set_ylabel("Draw share")
    ax.yaxis.set_major_formatter(PCT)
    ax.set_title("Draws get rarer as the long-run strength gap widens (2009/10–2015/16)")
    ax.legend(loc="lower left")
    save(fig, "cluster_draw_vs_strength_gap.png")


def fig_gap_features(d):
    fig, axes = plt.subplots(1, 4, figsize=(12, 2.8), gridspec_kw={"width_ratios": [1, 1, 1, 1.25]})
    for ax, c in zip(axes[:3], GAP_COLS):
        if c == "abs_form_pts_diff":  # discrete: multiples of 0.2 points per game
            vc = d[c].round(1).value_counts().sort_index()
            ax.bar(vc.index, vc.values, width=0.17, color=BLUE, edgecolor=SURFACE, linewidth=0.6)
        else:
            ax.hist(d[c], bins=30, color=BLUE, edgecolor=SURFACE, linewidth=0.6)
        ax.set_title(LABELS[c], fontsize=9)
        ax.set_yticks([])
        ax.grid(False)
    corr = d[GAP_COLS + ["mkt_gap"]].corr("spearman").values
    names = [LABELS[c].strip("|").replace(" diff", "") for c in GAP_COLS] + ["market gap"]
    ax = axes[3]
    ax.imshow(corr, cmap=matplotlib.colors.LinearSegmentedColormap.from_list("seq", SEQ), vmin=0, vmax=1)
    for i in range(len(names)):
        for j in range(len(names)):
            ax.text(j, i, f"{corr[i, j]:.2f}", ha="center", va="center", fontsize=7,
                    color="white" if corr[i, j] > 0.6 else INK)
    ax.set_xticks(range(len(names)), names, rotation=45, ha="right", fontsize=7)
    ax.set_yticks(range(len(names)), names, fontsize=7)
    ax.grid(False)
    ax.set_title("Spearman correlation", fontsize=9)
    fig.suptitle("Three strength-gap variables: distributions and rank correlations (2009/10–2015/16)",
                 x=0.01, ha="left", fontweight="bold", fontsize=11)
    fig.tight_layout()
    save(fig, "cluster_gap_features.png")


def fig_model_selection(grid, specs):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.4))
    for fold, col in zip(sorted(grid.fold.unique()), [BLUE, ORANGE, AQUA, YELLOW]):
        g = grid[(grid.fold == fold) & (grid["cov"] == "full")].sort_values("k")
        a1.plot(g.k, g.bic - g.bic.min(), "o-", color=col, ms=6, mec=SURFACE, mew=1.5, label=f"fold {fold}")
        a2.plot(g.k[g.k > 1], g.silhouette[g.k > 1], "o-", color=col, ms=6, mec=SURFACE, mew=1.5, label=f"fold {fold}")
    a1.axvline(3, color=MUTED, lw=0.8, ls=(0, (2, 2)))
    a1.set(xlabel="number of components k", ylabel="BIC − lowest BIC of the fold",
           title="BIC by k (one-dimensional GMM on the gap)")
    a1.legend(fontsize=8)
    a2.axvline(3, color=MUTED, lw=0.8, ls=(0, (2, 2)))
    a2.set(xlabel="number of components k", ylabel="Silhouette", ylim=(0, 1),
           title="Silhouette (high for any cut of one variable)")
    for a in (a1, a2):
        a.set_xticks(range(1, 7))
    key = specs.key_feature.iloc[0]
    fig.suptitle(f"Grouping variable |{key}|, train seasons of each fold; three groups fixed in advance (dashed)",
                 x=0.01, ha="left", fontweight="bold", fontsize=11)
    fig.tight_layout()
    save(fig, "cluster_model_selection.png")


def fig_mixture(lab4, prof4, spec4):
    """Fold-4 train gap distribution with the three fitted components and the group boundaries."""
    tr = lab4[lab4.split == "train"]
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    ax.hist(tr.gap, bins=40, density=True, color=GRID, edgecolor=SURFACE, linewidth=0.6, label="train matches")
    x = np.linspace(0, tr.gap.max(), 400)
    total = np.zeros_like(x)
    for _, r in prof4.iterrows():
        dens = r.weight * np.exp(-0.5 * ((x - r.mean_gap) / r.sd_gap) ** 2) / (r.sd_gap * np.sqrt(2 * np.pi))
        total += dens
        ax.plot(x, dens, color=SEG_COLOR[r.segment], lw=1.8,
                label=f"{SEG_NAME[r.segment]}: mean {r.mean_gap:.2f}, {r.train_share:.0%} of matches")
    ax.plot(x, total, color=INK2, lw=1.2, ls=(0, (4, 2)), label="mixture")
    for c in [spec4.cut_1, spec4.cut_2]:
        ax.axvline(c, color=INK2, lw=0.8, ls=(0, (2, 2)))
        ax.text(c, ax.get_ylim()[1] * 0.97, f" {c:.2f}", fontsize=8, color=INK2, va="top")
    ax.set(xlabel=f"|{spec4.key_feature}| (goals per match)", ylabel="density",
           title="Three-component GMM on the strength gap (fold 4, train 2009/10–2013/14)")
    ax.legend(fontsize=7.5, loc="upper right")
    save(fig, "cluster_mixture.png")


def fig_segment_overview(outcomes, pred):
    o = outcomes[(outcomes["sample"].str.startswith("pooled")) & (outcomes.definition == "GMM")].set_index("segment").loc[SEGMENTS]
    p = pred[pred.definition == "GMM"].set_index("segment").loc[SEGMENTS]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 3.2), gridspec_kw={"width_ratios": [1.5, 1]})
    stacked_outcomes(a1, o, [f"{SEG_NAME[s]}\n(n={n})" for s, n in zip(SEGMENTS, o.n)])
    a1.legend(ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0), fontsize=8)
    a1.set_title(f"Outcomes by match type (χ² p = {o.p_chi2.iloc[0]:.1g})", pad=24)
    y = np.arange(3)
    a2.barh(y, p.market_skill, color=BLUE, height=0.55, edgecolor=SURFACE)
    for yi, v, f, m in zip(y, p.market_skill, p.ll_frequency, p.ll_market):
        a2.text(v + 0.004, yi, f"{v:.1%}  (log loss {f:.3f} → {m:.3f})", va="center", fontsize=8, color=INK2)
    a2.set_yticks(y, [SEG_NAME[s] for s in SEGMENTS])
    a2.invert_yaxis()
    a2.set_xlim(0, 0.32)
    a2.xaxis.set_major_formatter(PCT)
    a2.set_xlabel("Market skill vs in-type frequency baseline")
    a2.set_title("How predictable each type is", pad=24)
    fig.suptitle("Pooled test seasons 2012/13–2015/16", x=0.01, ha="left", fontsize=9, color=INK2, y=1.0)
    fig.tight_layout()
    save(fig, "cluster_segment_overview.png")


def fig_definitions(outcomes):
    o = outcomes[outcomes["sample"].str.startswith("pooled")]
    fig, ax = plt.subplots(figsize=(7.5, 3.4))
    y = np.arange(3)
    for off, name, col in [(-0.2, "GMM", BLUE), (0.0, "Tertiles of the gap", ORANGE), (0.2, "Earlier 3-gap GMM", AQUA)]:
        c = o[o.definition == name].set_index("segment").reindex(SEGMENTS)
        ok = c.n.notna().to_numpy()
        ax.hlines((y + off)[ok], c.D_ci_lo[ok], c.D_ci_hi[ok], color=col, lw=1.4)
        ax.plot(c.D[ok], (y + off)[ok], "o", color=col, ms=7, mec=SURFACE, mew=1.5,
                label=f"{name} (χ² p = {c.p_chi2.dropna().iloc[0]:.1g})")
    ax.set_yticks(y, [SEG_NAME[s] for s in SEGMENTS])
    ax.invert_yaxis()
    ax.xaxis.set_major_formatter(PCT)
    ax.set_xlabel("Draw rate in the type, pooled test seasons (95% Wilson CI)")
    ax.set_title("Draw rate by group under three ways of grouping")
    ax.legend(fontsize=8, loc="lower right")
    save(fig, "cluster_definition_comparison.png")


def fig_test_seasons(per):
    fig, ax = plt.subplots(figsize=(6.5, 3.4))
    seasons = sorted(per.season.unique())
    x = np.arange(len(seasons))
    for s in SEGMENTS:
        v = per[per.segment == s].set_index("season").loc[seasons]
        ax.plot(x, v.D, "o-", color=SEG_COLOR[s], ms=7, mec=SURFACE, mew=1.5, label=SEG_NAME[s])
    ax.set_xticks(x, [f"{s}\n(fold {i + 1})" for i, s in enumerate(seasons)], fontsize=8)
    ax.yaxis.set_major_locator(matplotlib.ticker.MultipleLocator(0.05))
    ax.yaxis.set_major_formatter(PCT)
    ax.set_ylabel("Draw rate")
    ax.set_title("Out-of-sample draw rate by type and test season", pad=22)
    ax.legend(fontsize=8, ncol=3, loc="lower left", bbox_to_anchor=(0, 1.0))
    save(fig, "cluster_test_seasons.png")


def main():
    d = load()
    grid = pd.read_csv(TABLES / "cluster_model_selection.csv")
    specs = pd.read_csv(TABLES / "cluster_fold_specs.csv")
    prof = pd.read_csv(TABLES / "cluster_profiles.csv")
    outcomes = pd.read_csv(TABLES / "cluster_segment_outcomes.csv")
    pred = pd.read_csv(TABLES / "cluster_predictability.csv")
    per = pd.read_csv(TABLES / "cluster_test_season_outcomes.csv")
    lab = pd.read_parquet(SEGMENTS_PATH)
    fig_draw_vs_gap(d)
    fig_gap_features(d)
    fig_model_selection(grid, specs)
    fig_mixture(lab[lab.fold == 4], prof[prof.fold == 4], specs[specs.fold == 4].iloc[0])
    fig_segment_overview(outcomes, pred)
    fig_definitions(outcomes)
    fig_test_seasons(per)
    print("saved:", sorted(p.name for p in FIGURES.glob("cluster_*.png")))


if __name__ == "__main__":
    main()
