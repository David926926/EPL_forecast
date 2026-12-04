"""Question 2, step 2: are the strength-gap groups different, and do they need their own models?

Inputs: the groups from src.clustering (most likely group `segment` and membership p_even / p_middle /
p_lopsided, fitted on each fold's train seasons), and the Question 1 models trained on all matches
(q1_predictions.parquet for test, q1_val_predictions.parquet for val).

Group models. For every fold, group and model x feature set (the gd38-only logit + 7 models x F1/F2/F3/T, the
same grid as Q1), a model learns from that group's train matches, is tuned on that group's val matches,
refit on the group's train+val matches, and then predicts EVERY val and test match.

Ways to predict a match, all scored on the same 1,520 test matches:
  global      the Q1 model (trained on all matches)
  hard        the model of the match's most likely group (the earlier "per-type" model)
  soft        membership-weighted: p_even x even model + p_middle x middle model + p_lopsided x lopsided model
  blend       0.5 x global + 0.5 x soft            (weight fixed in advance)
  blend_hard  0.5 x global + 0.5 x hard            (the earlier per-type + global blend)
  tuned       (1 - lambda) x global + lambda x soft, lambda in {0, 0.25, 0.5, 0.75, 1} chosen per fold by
              validation log loss (all val matches of the fold)
The final model of Q1 (top-5 ensemble) gets the same treatment: under each way, the average of the fold's five
members; its lambda is chosen on the ensemble's own validation predictions.
Main contrasts (fixed before this module was first run): the final model, blend vs global and soft vs global,
on all 1,520 test matches. Every other model x feature cell is reported as exploratory.
Predictability per group: skill = 1 - log loss / the group's own frequency baseline (outcome shares of that
group in the fold's train+val seasons), for the market and the final model, with bootstrap CIs.
Writes data/processed/q2_predictions.parquet, data/processed/per_type_predictions.parquet (hard group
predictions in the earlier per-type format, read by src.extra_models), report/tables/q2_groups_*.csv and
figures/q2_groups_*.png. Run after src.clustering: python -m src.q2_groups
"""
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from src.cluster_figures import AQUA, BLUE, INK, INK2, MUTED, ORANGE, SEG_COLOR, SEG_NAME, SURFACE, YELLOW, save
from src.clustering import SEGMENTS
from src.config import FOLDS, PROCESSED, SEGMENTS_PATH, TABLES
from src.evaluate import P_COLS as P, log_loss, per_match_logloss
from src.modeling import ALL_LAYERS, FEATURE_SETS, MODEL_ORDER, fit_predict, load_fold
from src.q1_global import FINAL, MEMBERS_PATH, PRED_PATH as Q1_PRED, VAL_PRED_PATH as Q1_VAL

PRED_PATH = PROCESSED / "q2_predictions.parquet"
PER_TYPE_PATH = PROCESSED / "per_type_predictions.parquet"
CELLS = [("logit", "Strength")] + [(m, l) for m in MODEL_ORDER for l in ALL_LAYERS]
REGIMES = ["global", "hard", "soft", "blend", "blend_hard", "tuned"]
REGIME_NAME = {"global": "global (all matches)", "hard": "own group's model", "soft": "group models, by membership",
               "blend": "0.5 global + 0.5 group (membership)", "blend_hard": "0.5 global + 0.5 own group",
               "tuned": "global + group, weight tuned on val"}
REGIME_COLOR = {"global": BLUE, "hard": ORANGE, "soft": YELLOW, "blend": AQUA, "blend_hard": "#7a5af5",
                "tuned": INK}
LAMBDAS = [0.0, 0.25, 0.5, 0.75, 1.0]
KEY = ["fold", "match_api_id"]
N_BOOT = 2000
G = [f"{c}_{s}" for s in SEGMENTS for c in P]          # group-model columns: p_H_even, p_D_even, ...


def label(model, layer):
    return ("strength_baseline", "-") if layer == "Strength" else (model, layer)


# ------------------------------------------------------------------ fitting the group models
def fit_group(fold, seg):
    d = load_fold(fold, groups=True)
    in_seg = (d.segment == seg).to_numpy()
    tr, va = (d.split == "train").to_numpy() & in_seg, (d.split == "val").to_numpy() & in_seg
    out, metas = [], []
    for model, layer in CELLS:
        t0 = time.time()
        pv, pt, meta, _ = fit_predict(d, model, FEATURE_SETS[layer], tr, va)
        m, l = label(model, layer)
        for split, pred in [("val", pv), ("test", pt)]:
            out.append(pred.assign(split=split, fold=fold["fold"], group=seg, model=m, layer=l))
        metas.append({**meta, "fold": fold["fold"], "group": seg, "model": m, "layer": l, "secs": time.time() - t0})
    return pd.concat(out, ignore_index=True), pd.DataFrame(metas)


def fit_all():
    jobs = [(f, s) for f in FOLDS for s in SEGMENTS]
    out = Parallel(n_jobs=6)(delayed(fit_group)(f, s) for f, s in jobs)
    return pd.concat([o for o, _ in out], ignore_index=True), pd.concat([m for _, m in out], ignore_index=True)


# ------------------------------------------------------------------ combining
def wide(group_preds, split):
    g = group_preds[group_preds.split == split]
    w = g.pivot_table(index=KEY + ["model", "layer"], columns="group", values=P)
    w.columns = [f"{c}_{s}" for c, s in w.columns]
    return w[G].reset_index()


def combine(w, glob, member):
    """All ways of predicting, for one split. w: group-model predictions (wide), glob: Q1 predictions."""
    x = w.merge(glob, on=KEY + ["model", "layer"]).merge(member, on=KEY)
    gm = np.stack([x[[f"{c}_{s}" for c in P]].to_numpy() for s in SEGMENTS], axis=1)     # (n, 3 groups, 3)
    memb = x[[f"p_{s}" for s in SEGMENTS]].to_numpy()
    own = x.segment.map({s: i for i, s in enumerate(SEGMENTS)}).to_numpy()
    glob_p = x[P].to_numpy()
    hard = gm[np.arange(len(x)), own]
    soft = (memb[:, :, None] * gm).sum(axis=1)
    base = x[KEY + ["model", "layer", "season", "y_int", "segment"]]
    ways = {"global": glob_p, "hard": hard, "soft": soft, "blend": 0.5 * glob_p + 0.5 * soft,
            "blend_hard": 0.5 * glob_p + 0.5 * hard}
    return pd.concat([base.assign(regime=r, **dict(zip(P, v.T))) for r, v in ways.items()], ignore_index=True)


def ensemble(df, members):
    """The final model under every way: average of the fold's top-5 members (picked on validation in Q1)."""
    out = []
    for k, mem in members.items():
        sub = df[(df.fold == k) & df.set_index(["model", "layer"]).index.isin(mem)]
        assert sub.groupby(["model", "layer"]).ngroups == len(mem)
        out.append(sub.groupby(["regime"] + KEY + ["season", "y_int", "segment"], as_index=False)[P].mean())
    return pd.concat(out, ignore_index=True).assign(model=FINAL[0], layer=FINAL[1])


def tune_lambda(val, test):
    """(1 - lambda) x global + lambda x soft; lambda chosen per fold and cell by validation log loss."""
    picks, out = [], []
    idx = KEY + ["model", "layer"]
    v = val[val.regime.isin(["global", "soft"])].pivot_table(index=idx + ["y_int"], columns="regime", values=P)
    t = test[test.regime.isin(["global", "soft"])].pivot_table(index=idx + ["season", "y_int", "segment"],
                                                              columns="regime", values=P)
    for (k, m, l), vv in v.groupby(level=["fold", "model", "layer"]):
        y = vv.index.get_level_values("y_int").to_numpy()
        g, s = vv.xs("global", axis=1, level=1)[P].to_numpy(), vv.xs("soft", axis=1, level=1)[P].to_numpy()
        losses = [log_loss((1 - lam) * g + lam * s, y) for lam in LAMBDAS]
        lam = LAMBDAS[int(np.argmin(losses))]
        picks.append({"fold": k, "model": m, "layer": l, "lambda": lam, **{f"val_ll_{x}": v_ for x, v_ in zip(LAMBDAS, losses)}})
        tt = t.xs((k, m, l), level=["fold", "model", "layer"], drop_level=False)
        p = (1 - lam) * tt.xs("global", axis=1, level=1)[P].to_numpy() + lam * tt.xs("soft", axis=1, level=1)[P].to_numpy()
        out.append(tt.index.to_frame(index=False).assign(regime="tuned", **dict(zip(P, p.T))))
    return pd.concat(out, ignore_index=True), pd.DataFrame(picks)


def add_baselines(preds, q1, member, seg_all):
    """frequency (all matches, from Q1), frequency_group (the group's own train+val outcome shares), market."""
    base = q1[q1.model.isin(["frequency", "market"])].drop(columns="segment").merge(member[KEY + ["segment"]], on=KEY)
    rows = [base[KEY + ["model", "layer", "season", "y_int", "segment"] + P].assign(regime="-")]
    t = base[base.model == "market"]
    fq = []
    for k in t.fold.unique():
        h = seg_all[(seg_all.fold == k) & seg_all.split.isin(["train", "val"])]
        for s in SEGMENTS:
            y = h[h.segment == s].y.map({"H": 0, "D": 1, "A": 2})
            f = np.bincount(y, minlength=3) / len(y)
            tt = t[(t.fold == k) & (t.segment == s)]
            fq.append(tt[KEY + ["season", "y_int", "segment"]].assign(model="frequency_group", layer="-", regime="-",
                                                                     **dict(zip(P, f))))
    rows.append(pd.concat(fq, ignore_index=True))
    rows[0].loc[rows[0].model == "frequency", "model"] = "frequency_all"
    return pd.concat([preds] + rows, ignore_index=True)


# ------------------------------------------------------------------ scoring
def summary(preds):
    rows = []
    for (r, m, l), g in preds.groupby(["regime", "model", "layer"]):
        for seg, gg in [("all", g)] + list(g.groupby("segment")):
            rows.append({"regime": r, "model": m, "layer": l, "segment": seg, "n": len(gg),
                         "log_loss": per_match_logloss(gg).mean()})
    s = pd.DataFrame(rows)
    ref = s[s.regime == "-"].pivot(index="segment", columns="model", values="log_loss")
    freq = ref.frequency_group.copy()
    freq["all"] = ref.loc["all", "frequency_all"]
    s["ll_frequency"] = s.segment.map(freq)
    s["ll_market"] = s.segment.map(ref.market)
    s["skill"] = 1 - s.log_loss / s.ll_frequency
    s["gap_closed"] = (s.ll_frequency - s.log_loss) / (s.ll_frequency - s.ll_market)
    return s


def bootstrap(preds):
    rows = []
    cells = [label(m, l) for m, l in CELLS] + [FINAL]
    for seg, gs in [("all", preds)] + list(preds.groupby("segment")):
        keyed = {k: g.sort_values(KEY) for k, g in gs.groupby(["regime", "model", "layer"])}
        ll = {k: per_match_logloss(g) for k, g in keyed.items()}
        n = len(ll[("-", "market", "-")])
        idx = np.random.default_rng(0).integers(0, n, size=(N_BOOT, n))

        def add(a, b):
            d = ll[a] - ll[b]
            boots = d[idx].mean(axis=1)
            rows.append({"segment": seg, "model": a[1], "layer": a[2], "a": a[0], "b": b[0] if b[0] != "-" else b[1],
                         "diff": d.mean(), "ci_lo": np.percentile(boots, 2.5), "ci_hi": np.percentile(boots, 97.5),
                         "p_better": (boots < 0).mean(), "n": n})

        for m, l in cells:
            for r in REGIMES[1:]:
                add((r, m, l), ("global", m, l))
            for r in REGIMES:
                add((r, m, l), ("-", "market", "-"))
    return pd.DataFrame(rows)


def predictability(preds):
    """Skill vs the group's own frequency baseline, for the market and the final model (global), with CIs."""
    rows = []
    rng = np.random.default_rng(0)
    for seg in ["all"] + SEGMENTS:
        g = preds if seg == "all" else preds[preds.segment == seg]
        get = lambda r, m: per_match_logloss(g[(g.regime == r) & (g.model == m)].sort_values(KEY))
        f = get("-", "frequency_all" if seg == "all" else "frequency_group")
        ref = g[(g.regime == "-") & (g.model == "market")].sort_values(KEY)
        idx = rng.integers(0, len(f), size=(N_BOOT, len(f)))
        row = {"segment": seg, "n": len(f), "draw_rate": (ref.y_int == 1).mean(), "ll_frequency": f.mean()}
        for name, ll in [("market", get("-", "market")), ("model", get("global", FINAL[0])),
                         ("model_blend", get("blend", FINAL[0]))]:
            boots = 1 - ll[idx].mean(axis=1) / f[idx].mean(axis=1)
            row.update({f"ll_{name}": ll.mean(), f"skill_{name}": 1 - ll.mean() / f.mean(),
                        f"skill_{name}_lo": np.percentile(boots, 2.5), f"skill_{name}_hi": np.percentile(boots, 97.5)})
        row["gap_closed_model"] = (row["ll_frequency"] - row["ll_model"]) / (row["ll_frequency"] - row["ll_market"])
        rows.append(row)
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ figures
def fig_predictability(pr):
    q = pr[pr.segment != "all"].set_index("segment").loc[SEGMENTS]
    fig, ax = plt.subplots(figsize=(7.8, 3.4))
    y = np.arange(len(SEGMENTS))
    for off, name, col, lab in [(-0.15, "market", INK, "Betting market"), (0.15, "model", BLUE, "Final model (Q1)")]:
        ax.hlines(y + off, q[f"skill_{name}_lo"], q[f"skill_{name}_hi"], color=col, lw=1.6)
        ax.plot(q[f"skill_{name}"], y + off, "o", color=col, ms=7, mec=SURFACE, mew=1.3, label=lab)
    ax.axvline(0, color=INK2, lw=1)
    ax.set_yticks(y, [f"{SEG_NAME[s]}\n{int(r.n)} matches, {r.draw_rate:.0%} draws" for s, r in q.iterrows()], fontsize=8)
    ax.invert_yaxis()
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0))
    ax.set_xlabel("Skill = 1 − log loss / the group's own frequency baseline (95% bootstrap CI)")
    ax.set_title("Q2: how predictable each strength-gap group is (pooled test seasons)")
    ax.legend(fontsize=8, loc="center right")
    save(fig, "q2_groups_predictability.png")


def fig_regimes(bs):
    b = bs[(bs.model == FINAL[0]) & (bs.b == "global")]
    groups = ["all"] + SEGMENTS
    regs = REGIMES[1:]
    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    yt, yl = [], []
    yi = 0
    for seg in groups:
        for r in regs:
            row = b[(b.segment == seg) & (b.a == r)].iloc[0]
            ax.hlines(yi, row.ci_lo, row.ci_hi, color=REGIME_COLOR[r], lw=1.8)
            ax.plot(row["diff"], yi, "o", color=REGIME_COLOR[r], ms=6, mec=SURFACE, mew=1.2,
                    label=REGIME_NAME[r] if seg == "all" else None)
            yi += 1
        yt.append(yi - (len(regs) + 1) / 2)
        yl.append(f"{'All matches' if seg == 'all' else SEG_NAME[seg]} (n={int(row.n)})")
        yi += 1
    ax.axvline(0, color=INK2, lw=1)
    ax.set_yticks(yt, yl)
    ax.invert_yaxis()
    ax.set_xlabel("Δ log loss vs the global model (negative = better than global), 95% bootstrap CI")
    ax.set_title("Q2: the final model with group models, against the same model trained on all matches")
    ax.legend(fontsize=7.5, loc="upper right")
    save(fig, "q2_groups_regimes.png")


def main():
    t0 = time.time()
    group_preds, meta = fit_all()
    meta.to_csv(TABLES / "q2_groups_tuning.csv", index=False)
    seg_all = pd.read_parquet(SEGMENTS_PATH)
    member = seg_all[["fold", "match_api_id", "segment", "p_even", "p_middle", "p_lopsided"]]
    q1, q1v = pd.read_parquet(Q1_PRED), pd.read_parquet(Q1_VAL)
    cells = [label(m, l) for m, l in CELLS]
    in_cells = lambda df: df[df.set_index(["model", "layer"]).index.isin(cells)][KEY + ["model", "layer", "season", "y_int"] + P]
    val = combine(wide(group_preds, "val"), in_cells(q1v), member)
    test = combine(wide(group_preds, "test"), in_cells(q1), member)
    mem = pd.read_csv(MEMBERS_PATH)
    mem = {r.fold: [tuple(x.split(" ")) for x in r.members.split("; ")]
           for r in mem[mem.selection == FINAL[0]].itertuples()}
    val = pd.concat([val, ensemble(val, mem)], ignore_index=True)
    test = pd.concat([test, ensemble(test, mem)], ignore_index=True)
    tuned, lam = tune_lambda(val, test)
    preds = add_baselines(pd.concat([test, tuned], ignore_index=True), q1, member, seg_all)
    assert preds.groupby(["regime", "model", "layer"]).size().eq(1520).all()
    preds.to_parquet(PRED_PATH, index=False)
    lam.to_csv(TABLES / "q2_groups_lambda.csv", index=False)

    # hard group predictions in the earlier per-type format (each group's own test matches), for src.extra_models
    pt = preds[(preds.regime == "hard") & (preds.model != FINAL[0])]
    base = preds[(preds.regime == "-") & preds.model.isin(["frequency_group", "market"])].replace({"frequency_group": "frequency"})
    pd.concat([pt, base], ignore_index=True).drop(columns="regime").to_parquet(PER_TYPE_PATH, index=False)

    sm = summary(preds)
    sm.to_csv(TABLES / "q2_groups_summary.csv", index=False)
    bs = bootstrap(preds)
    bs.to_csv(TABLES / "q2_groups_bootstrap.csv", index=False)
    pr = predictability(preds)
    pr.to_csv(TABLES / "q2_groups_predictability.csv", index=False)
    fig_predictability(pr)
    fig_regimes(bs)

    pd.set_option("display.width", 220)
    print("predictability:\n", pr.round(4).to_string(index=False))
    f = sm[sm.model == FINAL[0]].pivot(index="regime", columns="segment", values="log_loss")
    print("\nfinal model, log loss by way of predicting:\n", f.round(4).to_string())
    print("\nfinal model vs global:\n", bs[(bs.model == FINAL[0]) & (bs.b == "global")]
          [["segment", "a", "diff", "ci_lo", "ci_hi"]].round(4).to_string(index=False))
    print("\nlambda of the final model:\n", lam[lam.model == FINAL[0]][["fold", "lambda"]].to_string(index=False))
    print("\nlambda over all cells:\n", lam["lambda"].value_counts().sort_index().to_string())
    best = sm[(sm.segment == "all") & (sm.regime != "-")].nsmallest(10, "log_loss")
    print("\nlowest test log loss (exploratory):\n", best[["regime", "model", "layer", "log_loss", "gap_closed"]].round(4).to_string(index=False))
    print(f"\ndone in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
