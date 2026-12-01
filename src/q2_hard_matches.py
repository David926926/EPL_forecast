"""Research question 2: which matches are hardest to predict, and what makes them hard?

Diagnosis only: no new prediction models. "Forecasters" are the final Q1 model (top-5 ensemble) and the betting
market, both on the 1,520 test matches.

Part 1  What makes a match hard? For each match, difficulty = the forecaster's log loss minus the log loss of
        the frequency baseline (past outcome shares). Below 0 means the forecast helped on that match.
        A linear regression of difficulty on pre-match traits, all at once, so each trait is judged with the
        others held fixed. Continuous traits are standardised (effect per 1 SD); coefficients get bootstrap
        intervals (2,000 resamples of matches). Traits:
          strength gap        |38-match goal-difference gap|
          rating gap          |starting-XI rating gap|
          form gap            |5-match points gap|
          form vs strength    1 if recent form points the other way from the 38-match gap
          away side stronger  1 if the away team has the better 38-match goal difference
          early season        1 for rounds 1-10
          promoted club       1 if a newly promoted club plays
          rest gap            |difference in rest days|
Part 2  How much harder? Skill (1 - log loss / the group's own baseline log loss, baseline = that group's
        outcome shares in the fold's train + val seasons) by strength-gap quintile and by the binary traits.
        Quintile cut points come from each fold's train + val seasons.
Writes report/tables/q2_*.csv and figures/q2_hard_matches.png. Run after src.q1_global: python -m src.q2_hard_matches
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.clustering import SEGMENTS_PATH, TABLES, wilson
from src.cluster_figures import BLUE, INK, INK2, MUTED, SURFACE, save
from src.config import FEATURES_PATH, FOLDS, MARKET_PATH
from src.q1_global import FINAL, PRED_PATH as Q1_PRED

P = ["p_H", "p_D", "p_A"]
M = ["m_H", "m_D", "m_A"]
KEY = ["fold", "match_api_id"]
EPS = 1e-15
N_BOOT = 2000
SEED = 0
TRAITS = [  # column, label, standardise
    ("abs_gd38_diff", "Strength gap (per 1 SD)", True),
    ("abs_xi_rating_diff", "Rating gap (per 1 SD)", True),
    ("abs_form_pts_diff", "Form gap (per 1 SD)", True),
    ("form_vs_strength", "Recent form contradicts strength", False),
    ("away_stronger", "Away side stronger", False),
    ("early", "Early season (rounds 1-10)", False),
    ("promoted", "Promoted club plays", False),
    ("abs_rest_diff", "Rest-day gap (per 1 SD)", True),
]


def load():
    q1 = pd.read_parquet(Q1_PRED)
    model = q1[(q1.model == FINAL[0]) & (q1.layer == FINAL[1])][KEY + ["y_int"] + P]
    freq = q1[q1.model == "frequency"][KEY + P].rename(columns=dict(zip(P, ["f_H", "f_D", "f_A"])))
    mk = pd.read_parquet(MARKET_PATH)[["match_api_id", "p_mkt_H", "p_mkt_D", "p_mkt_A"]]
    mk.columns = ["match_api_id"] + M
    f = pd.read_parquet(FEATURES_PATH)
    f["form_vs_strength"] = ((np.sign(f.form_pts_diff) * np.sign(f.gd38_diff)) < 0).astype(int)
    f["away_stronger"] = (f.gd38_diff < 0).astype(int)
    f["early"] = (f.stage <= 10).astype(int)
    f["promoted"] = ((f.home_promoted + f.away_promoted) > 0).astype(int)
    f["abs_rest_diff"] = f.rest_diff.abs()
    cols = ["match_api_id", "season"] + [t for t, _, _ in TRAITS]
    d = model.merge(freq, on=KEY).merge(mk, on="match_api_id").merge(f[cols], on="match_api_id")
    assert len(d) == 1520
    y = d.y_int.to_numpy()
    take = lambda c: -np.log(np.clip(d[c].to_numpy()[np.arange(len(d)), y], EPS, 1))
    d["ll_freq"], d["ll_model"], d["ll_market"] = take(["f_H", "f_D", "f_A"]), take(P), take(M)
    d["diff_model"] = d.ll_model - d.ll_freq
    d["diff_market"] = d.ll_market - d.ll_freq
    return d.sort_values(KEY).reset_index(drop=True)


# ------------------------------------------------------------------ part 1: regression
def design(d):
    X = []
    for c, _, std in TRAITS:
        v = d[c].to_numpy(float)
        X.append((v - v.mean()) / v.std() if std else v)
    return np.column_stack([np.ones(len(d))] + X)


def part1(d):
    X = design(d)
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, len(d), size=(N_BOOT, len(d)))
    rows = []
    for who in ["market", "model"]:
        y = d[f"diff_{who}"].to_numpy()
        beta = np.linalg.lstsq(X, y, rcond=None)[0]
        boots = np.array([np.linalg.lstsq(X[i], y[i], rcond=None)[0] for i in idx])
        r2 = 1 - ((y - X @ beta) ** 2).sum() / ((y - y.mean()) ** 2).sum()
        for j, (c, label, std) in enumerate(TRAITS, start=1):
            lo, hi = np.percentile(boots[:, j], [2.5, 97.5])
            rows.append({"forecaster": who, "trait": c, "label": label, "effect": beta[j], "ci_lo": lo, "ci_hi": hi,
                         "significant": bool(lo > 0 or hi < 0), "harder_when_higher": beta[j] > 0, "r2": r2,
                         "mean_difficulty": y.mean()})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ part 2: how much harder
def gap_quintiles(d):
    seg = pd.read_parquet(SEGMENTS_PATH)[["fold", "match_api_id", "split"]]
    f = pd.read_parquet(FEATURES_PATH)[["match_api_id", "abs_gd38_diff", "y_int"]]
    allf = seg.merge(f, on="match_api_id")
    q = pd.Series(index=d.index, dtype=object)
    hist = {}
    for fold in FOLDS:
        x = allf[allf.fold == fold["fold"]]
        h = x[x.split.isin(["train", "val"])]
        cuts = h.abs_gd38_diff.quantile([0.2, 0.4, 0.6, 0.8]).to_numpy()
        h = h.assign(bin=np.searchsorted(cuts, h.abs_gd38_diff.to_numpy(), side="right") + 1)
        hist[fold["fold"]] = h
        t = d[d.fold == fold["fold"]]
        q.loc[t.index] = np.searchsorted(cuts, t.abs_gd38_diff.to_numpy(), side="right") + 1
    return q.astype(int), hist


def skill_table(d, groups, hist_groups):
    """Skill against each group's own past outcome shares (fold train + val)."""
    rows = []
    rng = np.random.default_rng(SEED)
    y = d.y_int.to_numpy()
    base = np.empty(len(d))
    for fold in FOLDS:
        k = fold["fold"]
        h = hist_groups[k]
        shares = h.groupby("g").y_int.value_counts(normalize=True).unstack(fill_value=0).reindex(columns=[0, 1, 2], fill_value=0)
        m = (d.fold == k).to_numpy()
        pr = shares.reindex(groups[m]).fillna(1 / 3).to_numpy()
        base[m] = -np.log(np.clip(pr[np.arange(m.sum()), y[m]], EPS, 1))
    for g in pd.unique(groups):
        s = groups == g
        x = d[s]
        row = {"group": g, "matches": int(s.sum()), "draw": (x.y_int == 1).mean(), "ll_base": base[s].mean(),
               "ll_market": x.ll_market.mean(), "ll_model": x.ll_model.mean()}
        for who in ["market", "model"]:
            ll = x[f"ll_{who}"].to_numpy()
            b = base[s]
            i = rng.integers(0, s.sum(), size=(N_BOOT, s.sum()))
            sk = 1 - ll[i].mean(1) / b[i].mean(1)
            row[f"skill_{who}"] = 1 - ll.mean() / b.mean()
            row[f"skill_{who}_lo"], row[f"skill_{who}_hi"] = np.percentile(sk, [2.5, 97.5])
        rows.append(row)
    return pd.DataFrame(rows)


def part2(d):
    q, hist = gap_quintiles(d)
    hq = {k: h.assign(g="Gap Q" + h.bin.astype(str)) for k, h in hist.items()}
    t1 = skill_table(d, ("Gap Q" + q.astype(str)).to_numpy(), hq).sort_values("group").assign(trait="strength gap")
    out = [t1]
    f = pd.read_parquet(FEATURES_PATH)
    f["early"] = np.where(f.stage <= 10, "Rounds 1-10", "Rounds 11-38")
    f["promoted"] = np.where((f.home_promoted + f.away_promoted) > 0, "Promoted club plays", "No promoted club")
    f["form_vs_strength"] = np.where((np.sign(f.form_pts_diff) * np.sign(f.gd38_diff)) < 0,
                                     "Form contradicts strength", "Form agrees with strength")
    seg = pd.read_parquet(SEGMENTS_PATH)[["fold", "match_api_id", "split"]]
    for trait in ["early", "promoted", "form_vs_strength"]:
        allf = seg.merge(f[["match_api_id", "y_int", trait]], on="match_api_id")
        hg = {fo["fold"]: allf[(allf.fold == fo["fold"]) & allf.split.isin(["train", "val"])].rename(columns={trait: "g"})
              for fo in FOLDS}
        groups = d[["match_api_id"]].merge(f[["match_api_id", trait]], on="match_api_id")[trait].to_numpy()
        out.append(skill_table(d, groups, hg).sort_values("group").assign(trait=trait))
    return pd.concat(out, ignore_index=True)


def figure(reg, sk):
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8), gridspec_kw={"width_ratios": [1.15, 1]})
    ax = axes[0]
    q = sk[sk.trait == "strength gap"].reset_index(drop=True)
    x = np.arange(len(q))
    for who, col, dx in [("market", INK, -0.18), ("model", BLUE, 0.18)]:
        ax.bar(x + dx, q[f"skill_{who}"], 0.34, color=col, label="Betting market" if who == "market" else "Our model (Q1)")
        ax.vlines(x + dx, q[f"skill_{who}_lo"], q[f"skill_{who}_hi"], color=INK2, lw=1)
    for xi, (_, r) in zip(x, q.iterrows()):
        ax.text(xi, max(r.skill_market_hi, r.skill_model_hi) + 0.01, f"draws {r.draw:.0%}", ha="center", fontsize=7.5, color=INK2)
    ax.axhline(0, color=INK2, lw=1)
    ax.set_xticks(x, [g.replace("Gap ", "") + ("\nclosest" if g.endswith("1") else "\nwidest" if g.endswith("5") else "") for g in q.group])
    ax.yaxis.set_major_locator(matplotlib.ticker.MultipleLocator(0.05))
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0))
    ax.set_ylabel("Skill vs the group's usual outcome shares")
    ax.set_title("How predictable, by strength-gap quintile", fontsize=10)
    ax.legend(fontsize=8, loc="upper left")

    ax = axes[1]
    r = reg[reg.forecaster == "market"].reset_index(drop=True)
    y = np.arange(len(r))
    ax.axvline(0, color=INK2, lw=1)
    for i, row in r.iterrows():
        ax.hlines(i, row.ci_lo, row.ci_hi, color=INK, lw=1.6)
        ax.plot(row.effect, i, "o", color=INK, mfc=INK if row.significant else SURFACE, ms=7)
    ax.set_yticks(y, r.label, fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlabel("Effect on the market's difficulty (log loss vs baseline)\nright = harder, left = easier")
    ax.set_title("What makes a match hard? Regression, all traits together", fontsize=10)
    fig.suptitle("Q2: which matches are hardest to predict? (1,520 test matches; filled = significant)",
                 x=0.01, ha="left", fontweight="bold", fontsize=11)
    fig.tight_layout()
    save(fig, "q2_hard_matches.png")


def main():
    d = load()
    reg = part1(d)
    sk = part2(d)
    reg.to_csv(TABLES / "q2_regression.csv", index=False)
    sk.to_csv(TABLES / "q2_skill_by_group.csv", index=False)
    figure(reg, sk)
    pd.set_option("display.width", 220)
    print("final Q1 model:", FINAL)
    print("\n=== Part 1: regression of difficulty on traits ===\n" + reg.round(4).to_string(index=False))
    print("\n=== Part 2: skill by group ===\n" + sk.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
