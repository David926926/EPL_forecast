"""Research question 2: does predictability vary with the strength gap, and does training per match type help?

Match types (even / middle / lopsided) come from Step 4 (GMM on three absolute gap features, fit per fold on
train seasons). For the SAME test matches, three ways of predicting with the same model and features:
  per-type  trained only on matches of that type (Step 5 predictions);
  global    the Q1 model trained on all matches (src.q1_global predictions);
  blend     0.5 x per-type + 0.5 x global (weight fixed in advance).
Main comparison (pre-specified): the Q1 best model chosen on validation. All other model x feature cells are
reported as exploratory. Predictability per type = skill vs that type's own frequency baseline, for the
market and for each approach.
Writes report/tables/q2_*.csv and figures/q2_*.png. Run after src.per_type_models and src.q1_global.
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from src.clustering import SEGMENTS, SEGMENTS_PATH, TABLES, wilson
from src.cluster_figures import AQUA, BLUE, INK, INK2, MUTED, ORANGE, OUTCOME, SEG_NAME, SURFACE, save
from src.per_type_models import ALL_LAYERS, MODEL_ORDER, PRED_PATH as STEP5_PRED, per_match_logloss
from src.q1_global import BEST_PATH, MODEL_LABEL, PRED_PATH as Q1_PRED

KEY = ["fold", "match_api_id", "season", "y_int", "segment"]
P = ["p_H", "p_D", "p_A"]
N_BOOT = 2000
APPROACH_COLOR = {"per-type": ORANGE, "global": BLUE, "blend": AQUA, "market": INK}


def load():
    seg = pd.read_parquet(SEGMENTS_PATH)
    seg = seg[seg.split == "test"][["fold", "match_api_id", "segment"]]
    s5 = pd.read_parquet(STEP5_PRED)
    q1 = pd.read_parquet(Q1_PRED).merge(seg, on=["fold", "match_api_id"])
    assert len(q1) == len(pd.read_parquet(Q1_PRED))
    cells = [("strength_baseline", "-")] + [(m, l) for m in MODEL_ORDER for l in ALL_LAYERS]
    frames = []
    for m, l in cells:
        a = s5[(s5.model == m) & (s5.layer == l)][KEY + P]
        b = q1[(q1.model == m) & (q1.layer == l)][KEY + P]
        mg = a.merge(b, on=KEY, suffixes=("_s", "_g"))
        assert len(mg) == len(a) == len(b) == 1520, (m, l, len(a), len(b), len(mg))
        for name, w in [("per-type", 1.0), ("global", 0.0), ("blend", 0.5)]:
            f = mg[KEY].copy()
            for c in P:
                f[c] = w * mg[f"{c}_s"] + (1 - w) * mg[f"{c}_g"]
            frames.append(f.assign(model=m, layer=l, approach=name))
    for ref in ["frequency", "market"]:  # in-type frequency (Step 5) and market
        frames.append(s5[s5.model == ref][KEY + P].assign(model=ref, layer="-", approach=ref))
    return pd.concat(frames, ignore_index=True)


def summary(df):
    rows = []
    for (m, l, a), g in df.groupby(["model", "layer", "approach"]):
        for grp, gg in [("all", g)] + [(s, g[g.segment == s]) for s in SEGMENTS]:
            rows.append({"group": grp, "model": m, "layer": l, "approach": a, "n": len(gg),
                         "log_loss": per_match_logloss(gg).mean(), "mean_p_draw": gg.p_D.mean()})
    s = pd.DataFrame(rows)
    ref = s[s.approach.isin(["frequency", "market"])].pivot(index="group", columns="approach", values="log_loss")
    s["ll_frequency"] = s.group.map(ref.frequency)
    s["ll_market"] = s.group.map(ref.market)
    s["skill"] = 1 - s.log_loss / s.ll_frequency
    s["gap_closed"] = (s.ll_frequency - s.log_loss) / (s.ll_frequency - s.ll_market)
    return s


def bootstrap(df):
    rows = []
    keyed = {k: g.sort_values(["fold", "match_api_id"]).reset_index(drop=True)
             for k, g in df.groupby(["model", "layer", "approach"])}
    ll = {k: per_match_logloss(g) for k, g in keyed.items()}
    segs = next(iter(keyed.values())).segment.to_numpy()
    for grp in ["all"] + SEGMENTS:
        sel = np.arange(len(segs)) if grp == "all" else np.flatnonzero(segs == grp)
        idx = np.random.default_rng(0).integers(0, len(sel), size=(N_BOOT, len(sel)))
        for (m, l, a) in ll:
            if a != "per-type":
                continue
            for x, y in [("per-type", "global"), ("blend", "global"), ("blend", "per-type")]:
                d = (ll[(m, l, x)] - ll[(m, l, y)])[sel]
                boots = d[idx].mean(axis=1)
                rows.append({"group": grp, "model": m, "layer": l, "contrast": f"{x} − {y}", "diff": d.mean(),
                             "ci_lo": np.percentile(boots, 2.5), "ci_hi": np.percentile(boots, 97.5), "n": len(sel)})
            for x in ["per-type", "global", "blend"]:
                d = (ll[(m, l, x)] - ll[("market", "-", "market")])[sel]
                boots = d[idx].mean(axis=1)
                rows.append({"group": grp, "model": m, "layer": l, "contrast": f"{x} − market", "diff": d.mean(),
                             "ci_lo": np.percentile(boots, 2.5), "ci_hi": np.percentile(boots, 97.5), "n": len(sel)})
    return pd.DataFrame(rows)


def outcomes(df):
    g = df[(df.approach == "market")]
    tab = pd.crosstab(g.segment, g.y_int).reindex(index=SEGMENTS, columns=[0, 1, 2])
    chi2, p, _, _ = stats.chi2_contingency(tab)
    out = tab.div(tab.sum(1), axis=0).rename(columns={0: "H", 1: "D", 2: "A"})
    out["n"] = tab.sum(1)
    out["chi2_p"] = p
    return out.reset_index()


def fig_overview(oc, sm, best):
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.6), gridspec_kw={"width_ratios": [1, 1.25]})
    ax = axes[0]
    y = np.arange(len(SEGMENTS))
    left = np.zeros(len(SEGMENTS))
    for c, name in [("H", "home win"), ("D", "draw"), ("A", "away win")]:
        v = oc.set_index("segment").loc[SEGMENTS, c].to_numpy()
        ax.barh(y, v, left=left, color=OUTCOME[c], label=name, height=0.6)
        for yi, (l, w) in enumerate(zip(left, v)):
            ax.text(l + w / 2, yi, f"{w:.0%}", ha="center", va="center", color="white", fontsize=8.5)
        left += v
    ax.set_yticks(y, [f"{SEG_NAME[s]} (n={n})" for s, n in zip(SEGMENTS, oc.set_index('segment').loc[SEGMENTS, 'n'])])
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0))
    ax.legend(fontsize=7.5, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False)
    ax.set_title("Outcome shares by match type (test seasons)", pad=22)

    ax = axes[1]
    m, l = best
    rows = [("market", sm[(sm.approach == "market")])] + \
           [(a, sm[(sm.model == m) & (sm.layer == l) & (sm.approach == a)]) for a in ["per-type", "global", "blend"]]
    for i, (a, q) in enumerate(rows):
        q = q.set_index("group").loc[SEGMENTS]
        ax.barh(y + (i - 1.5) * 0.19, q.skill, height=0.18, color=APPROACH_COLOR[a],
                label="market" if a == "market" else f"{a} ({MODEL_LABEL[m]} {l})")
    ax.axvline(0, color=INK2, lw=1)
    ax.set_yticks(y, [SEG_NAME[s] for s in SEGMENTS])
    ax.invert_yaxis()
    ax.xaxis.set_major_locator(matplotlib.ticker.MultipleLocator(0.05))
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0))
    ax.set_xlabel("Skill = 1 − log loss / log loss of the type's frequency baseline")
    ax.set_title("Predictability by match type")
    ax.legend(fontsize=7.5, loc="upper left", bbox_to_anchor=(1.01, 1))
    fig.tight_layout()
    save(fig, "q2_outcomes_predictability.png")


def fig_contrasts(bs, best):
    cells = [best, ("strength_baseline", "-")] + [(m, best[1]) for m in MODEL_ORDER if (m, best[1]) != best] + \
            [("logit", l) for l in ALL_LAYERS if ("logit", l) != best and l != best[1]]
    lab = lambda c: f"{MODEL_LABEL[c[0]]}" + ("" if c[1] == "-" else f" {c[1]}") + ("  [Q1 best]" if c == best else "")
    fig, axes = plt.subplots(1, 4, figsize=(15, 0.42 * len(cells) + 1.8), sharey=True)
    for ax, grp in zip(axes, ["all"] + SEGMENTS):
        ax.axvline(0, color=INK2, lw=1)
        for contrast, mk, dy, col in [("per-type − global", "o", -0.15, ORANGE), ("blend − global", "s", 0.15, AQUA)]:
            for yi, c in enumerate(cells):
                r = bs[(bs.group == grp) & (bs.model == c[0]) & (bs.layer == c[1]) & (bs.contrast == contrast)].iloc[0]
                sig = r.ci_hi < 0 or r.ci_lo > 0
                ax.hlines(yi + dy, r.ci_lo, r.ci_hi, color=col, lw=1.4)
                ax.plot(r["diff"], yi + dy, mk, color=col, mfc=col if sig else SURFACE, ms=5.5)
        ax.set_yticks(range(len(cells)), [lab(c) for c in cells], fontsize=8)
        ax.invert_yaxis()
        ax.set_title("All test matches" if grp == "all" else SEG_NAME[grp])
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(4))
        ax.set_xlabel("Δ log loss vs global (negative = better than global)", fontsize=8)
    axes[0].plot([], [], "o", color=ORANGE, label="per-type − global")
    axes[0].plot([], [], "s", color=AQUA, label="blend − global")
    axes[0].legend(fontsize=7.5, loc="lower left")
    fig.suptitle("Q2: training per match type vs the global model, 95% bootstrap CIs (filled = significant)",
                 x=0.01, ha="left", fontweight="bold", fontsize=11)
    fig.tight_layout()
    save(fig, "q2_regime_contrasts.png")


def main():
    best = tuple(pd.read_csv(BEST_PATH).query("chosen").iloc[0][["model", "layer"]])
    df = load()
    sm = summary(df)
    bs = bootstrap(df)
    oc = outcomes(df)
    sm.to_csv(TABLES / "q2_summary.csv", index=False)
    bs.to_csv(TABLES / "q2_bootstrap.csv", index=False)
    oc.to_csv(TABLES / "q2_outcomes.csv", index=False)
    fig_overview(oc, sm, best)
    fig_contrasts(bs, best)

    pd.set_option("display.width", 200)
    print("Q1 best:", best)
    print("\noutcomes:\n", oc.round(3).to_string(index=False))
    m, l = best
    print("\nbest model by approach:\n", sm[((sm.model == m) & (sm.layer == l)) | sm.approach.isin(["frequency", "market"])]
          .round(4).to_string(index=False))
    print("\ncontrasts for best:\n", bs[(bs.model == m) & (bs.layer == l)].round(4).to_string(index=False))
    for c in ["per-type − global", "blend − global"]:
        b = bs[bs.contrast == c]
        print(f"\n{c}: count of cells better / significantly better / significantly worse, by group")
        print(b.groupby("group").apply(lambda g: pd.Series({"cells": len(g), "better": (g["diff"] < 0).sum(),
                                                             "sig_better": (g.ci_hi < 0).sum(),
                                                             "sig_worse": (g.ci_lo > 0).sum()})).to_string())


if __name__ == "__main__":
    main()
