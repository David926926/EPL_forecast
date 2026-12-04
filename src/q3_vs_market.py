"""Research question 3: where and why does our model fall short of the bookmakers?

Our model = the final Q1 model, the top-5 ensemble (members picked on validation only). Market = the six bookmakers'
average, margin removed. All on the 1,520 test matches (2012/13-2015/16). Odds are never a model input.

Part 1  Where is the gap? Log loss of model vs market by match trait (strength-gap quintile, who the
        market favours, season stage, promoted club), paired bootstrap CIs.
Part 2  Does the model know anything the market does not? Stacking: a logarithmic opinion pool
        p ~ p_model^a * p_market^b * exp(c_outcome), fitted on earlier test seasons only and scored on later
        ones (2013/14-2015/16). If the pool beats the market, public data adds something the odds lack.
Part 3  When they disagree, who is right, and what drives the disagreement? (a) bins of model-minus-market
        probability, with the actual outcome rate in each bin; (b) gradient boosting (XGBoost) predicting
        "model loss minus market loss" from pre-match features, season-grouped cross-validation, and SHAP
        values (XGBoost's own TreeSHAP) to show which traits make the market more or less accurate.
Part 4  Who is better calibrated, and is there a draw bias? Calibration of draw and home-win probabilities,
        and the draw error (actual draw - predicted draw) regressed on the strength gap, for both.
Writes report/tables/q3_*.csv and figures/q3_vs_market.png. Run after src.q1_global: python -m src.q3_vs_market
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.optimize import minimize

from src.clustering import wilson
from src.cluster_figures import AQUA, BLUE, INK, INK2, MUTED, ORANGE, SURFACE, save
from src.config import FEATURES_PATH, FOLDS, MARKET_PATH, TABLES
from src.features import F3_COLS
from src.modeling import fold_splits
from src.q1_global import FINAL, PRED_PATH as Q1_PRED

KEY = ["fold", "match_api_id"]
P = ["p_H", "p_D", "p_A"]
M = ["m_H", "m_D", "m_A"]
EPS = 1e-15
N_BOOT = 2000
SEED = 0
OUT = ["H", "D", "A"]


# ------------------------------------------------------------------ data
def load():
    q1 = pd.read_parquet(Q1_PRED)
    ens = q1[(q1.model == FINAL[0]) & (q1.layer == FINAL[1])][KEY + P]
    mk = pd.read_parquet(MARKET_PATH)[["match_api_id", "p_mkt_H", "p_mkt_D", "p_mkt_A"]]
    mk.columns = ["match_api_id"] + M
    f = pd.read_parquet(FEATURES_PATH)
    f["any_promoted"] = ((f.home_promoted + f.away_promoted) > 0).astype(int)
    seg = fold_splits()[["fold", "match_api_id", "split"]]
    cols = ["match_api_id", "season", "stage", "y_int", "abs_gd38_diff", "abs_xi_rating_diff", "any_promoted"]
    d = ens.merge(mk, on="match_api_id").merge(f[cols + [c for c in F3_COLS if c not in cols]], on="match_api_id")
    assert len(d) == 1520
    d = d.sort_values(KEY).reset_index(drop=True)
    y = d.y_int.to_numpy()
    d["ll_model"] = -np.log(np.clip(d[P].to_numpy()[np.arange(len(d)), y], EPS, 1))
    d["ll_market"] = -np.log(np.clip(d[M].to_numpy()[np.arange(len(d)), y], EPS, 1))
    d["gap"] = d.ll_model - d.ll_market  # > 0: market better on this match
    # strength-gap quintile, cut points from each fold's train + val seasons
    allf = seg.merge(f[["match_api_id", "abs_gd38_diff"]], on="match_api_id")
    q = []
    for fold in FOLDS:
        x = allf[allf.fold == fold["fold"]]
        cuts = x.loc[x.split.isin(["train", "val"]), "abs_gd38_diff"].quantile([0.2, 0.4, 0.6, 0.8]).to_numpy()
        t = d[d.fold == fold["fold"]]
        q.append(pd.Series(np.searchsorted(cuts, t.abs_gd38_diff.to_numpy(), side="right") + 1, index=t.index))
    d["gap_q"] = "Gap Q" + pd.concat(q).sort_index().astype(str)
    fav = d[M].to_numpy().argmax(1)
    d["favourite"] = np.array(["Home favourite", "Draw favourite", "Away favourite"])[fav]
    d["early"] = np.where(d.stage <= 10, "Rounds 1-10", "Rounds 11-38")
    d["promoted"] = np.where(d.any_promoted == 1, "Promoted club plays", "No promoted club")
    return d


def boot_mean(x, rng):
    idx = rng.integers(0, len(x), size=(N_BOOT, len(x)))
    b = x[idx].mean(1)
    return x.mean(), np.percentile(b, 2.5), np.percentile(b, 97.5)


# ------------------------------------------------------------------ part 1
def part1(d):
    rng = np.random.default_rng(SEED)
    rows = []
    groups = [("all", ["All matches"])] + [(t, sorted(d[t].unique())) for t in ["gap_q", "favourite", "early", "promoted"]]
    for trait, levels in groups:
        for g in levels:
            x = d if trait == "all" else d[d[trait] == g]
            m, lo, hi = boot_mean(x.gap.to_numpy(), rng)
            rows.append({"trait": trait, "group": g, "matches": len(x), "ll_model": x.ll_model.mean(),
                         "ll_market": x.ll_market.mean(), "gap": m, "ci_lo": lo, "ci_hi": hi,
                         "share_of_total_gap": x.gap.sum() / d.gap.sum()})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ part 2: stacking
def pool_probs(theta, lm, lk):
    a, b, cD, cA = theta
    z = a * lm + b * lk + np.array([0.0, cD, cA])
    z -= z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def fit_pool(lm, lk, y):
    nll = lambda t: -np.log(np.clip(pool_probs(t, lm, lk)[np.arange(len(y)), y], EPS, 1)).mean()
    return minimize(nll, x0=[0.5, 0.5, 0.0, 0.0], method="L-BFGS-B").x


def part2(d):
    lm, lk, y = np.log(np.clip(d[P].to_numpy(), EPS, 1)), np.log(np.clip(d[M].to_numpy(), EPS, 1)), d.y_int.to_numpy()
    rows, preds = [], []
    for fold in FOLDS[1:]:
        tr, te = (d.fold < fold["fold"]).to_numpy(), (d.fold == fold["fold"]).to_numpy()
        th = fit_pool(lm[tr], lk[tr], y[tr])
        p = pool_probs(th, lm[te], lk[te])
        preds.append(pd.DataFrame({"idx": np.flatnonzero(te), "ll_pool": -np.log(np.clip(p[np.arange(te.sum()), y[te]], EPS, 1))}))
        rows.append({"fold": fold["fold"], "fit_on": f"test seasons of folds 1-{fold['fold'] - 1}", "w_model": th[0],
                     "w_market": th[1], "c_draw": th[2], "c_away": th[3]})
    pr = pd.concat(preds).set_index("idx").sort_index()
    sub = d.loc[pr.index]
    rng = np.random.default_rng(SEED)
    res = []
    for name, other in [("pool vs market", sub.ll_market.to_numpy()), ("pool vs model", sub.ll_model.to_numpy())]:
        m, lo, hi = boot_mean(pr.ll_pool.to_numpy() - other, rng)
        res.append({"compare": name, "matches": len(pr), "ll_pool": pr.ll_pool.mean(), "ll_other": other.mean(),
                    "change": m, "ci_lo": lo, "ci_hi": hi})
    # weights on all 1,520 matches with a bootstrap interval (descriptive)
    th_all = fit_pool(lm, lk, y)
    bw = []
    for _ in range(300):
        i = rng.integers(0, len(y), len(y))
        bw.append(fit_pool(lm[i], lk[i], y[i])[:2])
    bw = np.array(bw)
    w = pd.DataFrame([{"weight": "model", "value": th_all[0], "ci_lo": np.percentile(bw[:, 0], 2.5), "ci_hi": np.percentile(bw[:, 0], 97.5)},
                      {"weight": "market", "value": th_all[1], "ci_lo": np.percentile(bw[:, 1], 2.5), "ci_hi": np.percentile(bw[:, 1], 97.5)}])
    return pd.DataFrame(rows), pd.DataFrame(res), w


# ------------------------------------------------------------------ part 3
def part3_bins(d):
    rows = []
    for k, o in enumerate(OUT):
        diff = d[P[k]] - d[M[k]]
        b = pd.qcut(diff, 5, labels=False)
        for i in range(5):
            x = d[b == i]
            hit = (x.y_int == k).to_numpy()
            lo, hi = wilson(hit.sum(), len(x))
            rows.append({"outcome": o, "bin": i + 1, "diff_lo": diff[b == i].min(), "diff_hi": diff[b == i].max(),
                         "matches": len(x), "model_prob": x[P[k]].mean(), "market_prob": x[M[k]].mean(),
                         "actual": hit.mean(), "actual_lo": lo, "actual_hi": hi,
                         "closer": "model" if abs(x[P[k]].mean() - hit.mean()) < abs(x[M[k]].mean() - hit.mean()) else "market"})
    return pd.DataFrame(rows)


FEATS = F3_COLS + ["abs_gd38_diff", "abs_xi_rating_diff", "market_fav_prob", "market_draw_prob", "disagreement"]


def part3_shap(d):
    x = d.copy()
    x["market_fav_prob"] = x[M].max(axis=1)
    x["market_draw_prob"] = x.m_D
    x["disagreement"] = (x[P].to_numpy() - x[M].to_numpy()).__abs__().sum(1)
    X, t = x[FEATS], x.gap.to_numpy()
    params = dict(n_estimators=300, max_depth=3, learning_rate=0.03, subsample=0.8, colsample_bytree=0.8,
                  min_child_weight=20, random_state=SEED, n_jobs=4)
    oof = np.zeros(len(t))
    for s in sorted(x.season.unique()):  # leave one test season out
        te = (x.season == s).to_numpy()
        oof[te] = xgb.XGBRegressor(**params).fit(X[~te], t[~te]).predict(X[te])
    r2 = 1 - ((t - oof) ** 2).sum() / ((t - t.mean()) ** 2).sum()
    corr = np.corrcoef(t, oof)[0, 1]
    model = xgb.XGBRegressor(**params).fit(X, t)
    contrib = model.get_booster().predict(xgb.DMatrix(X), pred_contribs=True)[:, :-1]
    rows = []
    for j, c in enumerate(FEATS):
        v = X[c].to_numpy()
        sd = v.std()
        rows.append({"feature": c, "mean_abs_shap": np.abs(contrib[:, j]).mean(),
                     "direction": np.corrcoef(v, contrib[:, j])[0, 1] if sd > 0 and contrib[:, j].std() > 0 else 0.0})
    imp = pd.DataFrame(rows).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
    fit = pd.DataFrame([{"target": "model log loss minus market log loss", "cv": "leave one test season out",
                         "oof_r2": r2, "oof_corr": corr, "matches": len(t)}])
    return imp, fit


# ------------------------------------------------------------------ part 4
def part4(d):
    rows = []
    for who, cols in [("model", P), ("market", M)]:
        for k, o in [(1, "D"), (0, "H")]:
            p = d[cols[k]]
            b = pd.qcut(p, 6, labels=False, duplicates="drop")
            for i in sorted(b.unique()):
                x = d[b == i]
                hit = (x.y_int == k).to_numpy()
                lo, hi = wilson(hit.sum(), len(x))
                rows.append({"who": who, "outcome": o, "bin": i + 1, "matches": len(x), "predicted": p[b == i].mean(),
                             "actual": hit.mean(), "actual_lo": lo, "actual_hi": hi})
    cal = pd.DataFrame(rows)
    # draw error vs strength gap: slope of (actual draw - predicted draw) on |gd38_diff|
    rng = np.random.default_rng(SEED)
    x = d.abs_gd38_diff.to_numpy()
    draw = (d.y_int == 1).to_numpy().astype(float)
    srows = []
    for who, col in [("model", "p_D"), ("market", "m_D")]:
        e = draw - d[col].to_numpy()
        slope, icpt = np.polyfit(x, e, 1)
        bs = [np.polyfit(x[i], e[i], 1)[0] for i in rng.integers(0, len(x), size=(N_BOOT, len(x)))]
        close = x <= np.quantile(x, 0.2)
        wide = x >= np.quantile(x, 0.8)
        srows.append({"who": who, "slope": slope, "ci_lo": np.percentile(bs, 2.5), "ci_hi": np.percentile(bs, 97.5),
                      "draw_error_closest_20pct": e[close].mean(), "draw_error_widest_20pct": e[wide].mean(),
                      "mean_pred_draw": d[col].mean(), "actual_draw": draw.mean()})
    return cal, pd.DataFrame(srows)


# ------------------------------------------------------------------ figure
def figure(p1, bins, imp, cal):
    fig, axes = plt.subplots(2, 2, figsize=(14, 9.5))
    ax = axes[0, 0]
    q = p1[p1.trait == "gap_q"].reset_index(drop=True)
    for i, r in q.iterrows():
        sig = r.ci_lo > 0 or r.ci_hi < 0
        ax.vlines(i, r.ci_lo, r.ci_hi, color=INK, lw=1.6)
        ax.plot(i, r.gap, "o", color=INK, mfc=INK if sig else SURFACE, ms=7)
    ax.axhline(0, color=INK2, lw=1)
    ax.set_xticks(range(len(q)), [g.replace("Gap ", "") + ("\n(closest)" if g.endswith("1") else "\n(widest)" if g.endswith("5") else "") for g in q.group])
    ax.set_ylabel("Log loss: our model minus market\n(above 0 = market better)")
    ax.set_title("1. Where is the gap? By strength-gap quintile", fontsize=10)

    ax = axes[0, 1]
    for o, col, name in [("H", BLUE, "home win"), ("D", ORANGE, "draw")]:
        b = bins[bins.outcome == o]
        ax.plot(b.bin, b.actual, "o-", color=col, lw=2, label=f"actual {name} rate")
        ax.plot(b.bin, b.model_prob, "s--", color=col, alpha=0.6, label=f"our model, {name}")
        ax.plot(b.bin, b.market_prob, "^:", color=col, alpha=0.6, label=f"market, {name}")
    ax.set_xticks(range(1, 6), ["model much\nlower", "", "agree", "", "model much\nhigher"])
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0))
    ax.set_title("3a. When they disagree, who is right?", fontsize=10)
    ax.legend(fontsize=7, ncol=2)

    ax = axes[1, 0]
    t = imp.head(8).iloc[::-1]
    ax.barh(range(len(t)), t.mean_abs_shap, color=[ORANGE if v > 0 else BLUE for v in t.direction])
    ax.set_yticks(range(len(t)), t.feature, fontsize=8)
    ax.set_xlabel("Mean |SHAP| (effect on model-minus-market loss)")
    ax.set_title("3b. What drives the gap? (orange: higher value = market better)", fontsize=10)

    ax = axes[1, 1]
    for who, col in [("model", BLUE), ("market", INK)]:
        c = cal[(cal.who == who) & (cal.outcome == "D")]
        ax.errorbar(c.predicted, c.actual, yerr=[c.actual - c.actual_lo, c.actual_hi - c.actual], fmt="o-", color=col,
                    capsize=2, label="our model" if who == "model" else "market")
    lim = [0.1, 0.4]
    ax.plot(lim, lim, color=MUTED, ls=(0, (3, 3)))
    ax.set_xlim(lim); ax.set_ylim(lim)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0))
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0))
    ax.set_xlabel("Predicted draw probability"); ax.set_ylabel("Actual draw rate")
    ax.set_title("4. Draw calibration (diagonal = perfect)", fontsize=10)
    ax.legend(fontsize=8)
    fig.suptitle("Q3: our model vs the bookmakers, 1,520 test matches", x=0.01, ha="left", fontweight="bold", fontsize=12)
    fig.tight_layout()
    save(fig, "q3_vs_market.png")


def main():
    d = load()
    p1 = part1(d)
    folds, stack, weights = part2(d)
    bins = part3_bins(d)
    imp, fit = part3_shap(d)
    cal, drawbias = part4(d)
    for name, t in [("gap", p1), ("stack_folds", folds), ("stack", stack), ("stack_weights", weights), ("disagree", bins),
                    ("shap", imp), ("shap_fit", fit), ("calibration", cal), ("draw_bias", drawbias)]:
        t.to_csv(TABLES / f"q3_{name}.csv", index=False)
    figure(p1, bins, imp, cal)
    pd.set_option("display.width", 220)
    for name, t in [("PART 1 gap by trait", p1), ("PART 2 stacking per fold", folds), ("PART 2 stacking result", stack),
                    ("PART 2 weights (all matches)", weights), ("PART 3a disagreement bins", bins),
                    ("PART 3b SHAP", imp.head(10)), ("PART 3b fit", fit), ("PART 4 draw bias", drawbias)]:
        print(f"\n=== {name} ===\n" + t.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
