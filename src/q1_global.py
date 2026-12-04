"""Research question 1: how well can pre-match data predict H/D/A, with which models and features?

Every model is trained on ALL matches of the fold's train seasons, tuned on ALL matches of the val season,
refit on train+val and scored once on every match of the test season (1,520 test matches in total).
Grid: 7 models x 4 feature sets.
  machine learning  logistic regression, decision tree (CART), random forest, LightGBM, XGBoost
  neural networks   MLP (one hidden layer of 16) and a deeper network (two hidden layers, 32 and 16)
  feature sets      F1 (ratings), F2 (+ team performance), F3 (+ form and context), T (team performance only)
plus the gd38-only logit ("strength") and the frequency / market baselines.

Ensembles: the average of the top-3 and top-5 models by validation log loss. For fold k only the validation
seasons of folds 1..k count, all of which end before fold k's test season. The top-5 ensemble is the final
Q1 model, fixed in advance; Questions 2 and 3 use it (FINAL).
The single best model by mean validation log loss is reported too (q1_best.csv).
Writes data/processed/q1_predictions.parquet, report/tables/q1_*.csv, figures/q1_*.png.
Run after src.clustering: python -m src.q1_global
"""
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from src.clustering import TABLES
from src.cluster_figures import BLUE, INK, INK2, MUTED, SURFACE, save
from src.config import FOLDS, PROCESSED
from src.modeling import baselines, load_fold, run
from src.per_type_models import ALL_LAYERS, INCREMENTS, LAYER_LABEL, MODEL_COLORS, MODEL_ORDER, per_match_logloss

PRED_PATH = PROCESSED / "q1_predictions.parquet"
BEST_PATH = TABLES / "q1_best.csv"
N_BOOT = 2000
P = ["p_H", "p_D", "p_A"]
KEY = ["fold", "match_api_id"]
Q1_MODELS = MODEL_ORDER + ["deep_mlp"]
COLORS = {**MODEL_COLORS, "deep_mlp": INK}
ENSEMBLES = {"ensemble_top3": 3, "ensemble_top5": 5}
FINAL = ("ensemble_top5", "-")
MODEL_LABEL = {"logit": "Logistic regression", "cart": "Decision tree", "random_forest": "Random forest",
               "lightgbm": "LightGBM", "xgboost": "XGBoost", "mlp": "MLP", "deep_mlp": "Deeper network",
               "strength_baseline": "gd38-only logit", "ensemble_top3": "Ensemble, top 3",
               "ensemble_top5": "Ensemble, top 5", "frequency": "Frequency", "market": "Market"}


def fit_fold(fold):
    d = load_fold(fold).assign(segment="all")
    preds, metas = [], []
    for name, pred in baselines(d, "all"):
        preds.append(pred.assign(fold=fold["fold"], model=name, layer="-"))
    for model, layer in [("logit", "Strength")] + [(m, l) for m in Q1_MODELS for l in ALL_LAYERS]:
        pred, meta, _ = run(d, model, layer, "segment", "all")
        label, lay = ("strength_baseline", "-") if layer == "Strength" else (model, layer)
        preds.append(pred.assign(fold=fold["fold"], model=label, layer=lay))
        metas.append({**meta, "fold": fold["fold"], "model": label, "layer": lay})
    return pd.concat(preds, ignore_index=True), pd.DataFrame(metas)


def best_by_validation(meta):
    v = meta.groupby(["model", "layer"], as_index=False).val_log_loss.mean().sort_values("val_log_loss")
    return v.reset_index(drop=True)


def ensembles(preds, meta):
    """Average of the top-k models by validation log loss over folds 1..k (no look-ahead)."""
    cands = preds[~preds.model.isin(["frequency", "market"])]
    out, picks = [], []
    for name, k_top in ENSEMBLES.items():
        for fold in FOLDS:
            k = fold["fold"]
            top = meta[meta.fold <= k].groupby(["model", "layer"]).val_log_loss.mean().nsmallest(k_top)
            picks.append({"ensemble": name, "fold": k, "members": "; ".join(f"{m} {l}" for m, l in top.index)})
            sub = cands[(cands.fold == k) & cands.set_index(["model", "layer"]).index.isin(top.index)]
            assert sub.groupby(["model", "layer"]).ngroups == k_top
            avg = sub.groupby(KEY + ["season", "y_int"], as_index=False)[P].mean()
            out.append(avg.assign(model=name, layer="-"))
    return pd.concat(out, ignore_index=True), pd.DataFrame(picks)


def summary(preds):
    rows = []
    for (m, l), g in preds.groupby(["model", "layer"]):
        ll = per_match_logloss(g)
        acc = (g[P].to_numpy().argmax(1) == g.y_int.to_numpy()).mean()
        rows.append({"model": m, "layer": l, "log_loss": ll.mean(), "accuracy": acc, "n": len(g)})
    s = pd.DataFrame(rows)
    ref = s.set_index("model").loc[["frequency", "market"], "log_loss"]
    s["skill"] = 1 - s.log_loss / ref["frequency"]
    s["gap_closed"] = (ref["frequency"] - s.log_loss) / (ref["frequency"] - ref["market"])
    return s.sort_values("log_loss").reset_index(drop=True)


def bootstrap(preds, best):
    keyed = {k: g.sort_values(KEY) for k, g in preds.groupby(["model", "layer"])}
    ll = {k: per_match_logloss(g) for k, g in keyed.items()}
    n = len(next(iter(ll.values())))
    idx = np.random.default_rng(0).integers(0, n, size=(N_BOOT, n))
    rows = []

    def add(kind, a, b):
        d = ll[a] - ll[b]
        boots = d[idx].mean(axis=1)
        rows.append({"kind": kind, "a": f"{a[0]} {a[1]}", "b": f"{b[0]} {b[1]}", "diff": d.mean(),
                     "ci_lo": np.percentile(boots, 2.5), "ci_hi": np.percentile(boots, 97.5), "n": n})

    for k in ll:
        if k[0] in ("frequency", "market"):
            continue
        add("vs_frequency", k, ("frequency", "-"))
        add("vs_market", k, ("market", "-"))
        add("vs_strength", k, ("strength_baseline", "-"))
        if k != best:
            add("vs_best", k, best)
    for m in Q1_MODELS:
        for a, b, _ in INCREMENTS:
            add("layer_increment", (m, a), (m, b))
    return pd.DataFrame(rows)


def fig_grid(sm, best):
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    ref = sm.set_index("model")
    for name, ls, col in [("frequency", (0, (1, 2)), MUTED), ("strength_baseline", (0, (5, 3)), MUTED),
                          ("ensemble_top5", "-", BLUE), ("market", "-", INK2)]:
        v = ref.loc[name, "log_loss"]
        ax.axhline(v, color=col, lw=1.4 if name == "ensemble_top5" else 1.2, ls=ls)
        ax.text(-0.35, v, f"{MODEL_LABEL[name]} {v:.4f}", va="top" if name == "ensemble_top5" else "bottom",
                ha="left", fontsize=7.5, color=col)
    x = np.arange(len(ALL_LAYERS))
    n = len(Q1_MODELS)
    for i, m in enumerate(Q1_MODELS):
        q = sm[sm.model == m].set_index("layer").loc[ALL_LAYERS]
        off = (i - (n - 1) / 2) * 0.06
        ax.plot(x[:3] + off, q.log_loss.iloc[:3], "o-", color=COLORS[m], ms=6, mec=SURFACE, mew=1.2,
                label=MODEL_LABEL[m])
        ax.plot(x[3] + off, q.log_loss.iloc[3], "D", color=COLORS[m], ms=6, mec=SURFACE, mew=1.2)
    b = sm[(sm.model == best[0]) & (sm.layer == best[1])].iloc[0]
    ax.plot(ALL_LAYERS.index(best[1]) + (Q1_MODELS.index(best[0]) - (n - 1) / 2) * 0.06, b.log_loss, "o", ms=14,
            mfc="none", mec=INK, mew=1.5, label="best single model on validation")
    ax.axvline(2.5, color=MUTED, lw=0.8, ls=(0, (2, 2)))
    ax.set_xticks(x, [LAYER_LABEL[l] + (" (ratings)" if l == "F1" else " (team only)" if l == "T" else "")
                      for l in ALL_LAYERS])
    ax.set_xlim(-0.4, 3.5)
    ax.set_ylabel("Log loss on 1,520 test matches (lower is better)")
    ax.set_title("Q1: every model and feature set, with the top-5 ensemble")
    ax.legend(fontsize=7.5, ncol=2, loc="upper left", bbox_to_anchor=(1.01, 1))
    save(fig, "q1_logloss_grid.png")


def fig_increments(bs):
    b = bs[bs.kind == "layer_increment"].copy()
    labels = {("F2", "F1"): "F2 − F1: team performance added to ratings",
              ("F3", "F2"): "F3 − F2: form and context added",
              ("F2", "T"): "F2 − T: ratings added to team performance"}
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.5), sharey=True)
    for ax, ((a, c), lab) in zip(axes, labels.items()):
        ax.axvline(0, color=INK2, lw=1)
        for yi, m in enumerate(Q1_MODELS):
            r = b[(b.a == f"{m} {a}") & (b.b == f"{m} {c}")].iloc[0]
            sig = r.ci_hi < 0 or r.ci_lo > 0
            ax.hlines(yi, r.ci_lo, r.ci_hi, color=COLORS[m], lw=1.6)
            ax.plot(r["diff"], yi, "o", color=COLORS[m], mfc=COLORS[m] if sig else SURFACE, ms=6)
        ax.set_yticks(range(len(Q1_MODELS)), [MODEL_LABEL[m] for m in Q1_MODELS])
        ax.invert_yaxis()
        ax.set_title(lab, fontsize=9)
        ax.set_xlabel("Δ log loss (negative = added features help)", fontsize=8)
    fig.suptitle("Q1: feature-layer increments, 95% bootstrap CIs (filled = significant)", x=0.01, ha="left",
                 fontweight="bold", fontsize=11)
    fig.tight_layout()
    save(fig, "q1_layer_increments.png")


def main():
    t0 = time.time()
    out = Parallel(n_jobs=len(FOLDS))(delayed(fit_fold)(f) for f in FOLDS)
    preds = pd.concat([p for p, _ in out], ignore_index=True)
    meta = pd.concat([m for _, m in out], ignore_index=True)
    ens, picks = ensembles(preds, meta)
    preds = pd.concat([preds, ens], ignore_index=True)
    preds.to_parquet(PRED_PATH, index=False)
    meta.to_csv(TABLES / "q1_tuning.csv", index=False)
    picks.to_csv(TABLES / "q1_ensemble_members.csv", index=False)

    val = best_by_validation(meta)
    best = tuple(val.iloc[0][["model", "layer"]])
    val.assign(chosen=lambda v: (v.model == best[0]) & (v.layer == best[1])).to_csv(BEST_PATH, index=False)
    sm = summary(preds)
    sm.to_csv(TABLES / "q1_summary.csv", index=False)
    bs = bootstrap(preds, best)
    bs.to_csv(TABLES / "q1_bootstrap.csv", index=False)
    fig_grid(sm, best)
    fig_increments(bs)

    pd.set_option("display.width", 200)
    pd.set_option("display.max_colwidth", 100)
    print("validation ranking:\n", val.head(10).round(4).to_string(index=False))
    print(f"\nbest single model on validation: {best}; final Q1 model: {FINAL}")
    print("\nensemble members:\n", picks.to_string(index=False))
    print("\ntest summary:\n", sm.round(4).to_string(index=False))
    keep = bs.kind.isin(["vs_market", "vs_best"]) & bs.a.str.startswith(("ensemble", "deep_mlp"))
    print("\nensembles and the deeper network:\n", bs[keep].round(4).to_string(index=False))
    print("\nlayer increments:\n", bs[bs.kind == "layer_increment"].round(4).to_string(index=False))
    print(f"\ndone in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
