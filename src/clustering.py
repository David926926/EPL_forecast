"""Question 2, step 1: group matches by the key feature that Question 1 picked on validation.

Runs after src.q1_global. For every backtest fold, using that fold's TRAIN seasons only:
  1. Key feature: read from q1_key_feature.csv (the one-feature logit with the lowest mean validation log loss
     over folds 1..k). The grouping variable is its absolute value, the size of the gap between the two teams
     (|gd38_diff| in every fold).
  2. Gaussian mixture with three components on the standardised gap (train mean / sd). Components are ordered
     by their mean: even < middle < lopsided. Three groups are fixed in advance; BIC and silhouette for
     k = 1..6 are reported to show how much natural cluster structure there is.
  3. Each match keeps its membership: p_even / p_middle / p_lopsided are the mixture's posterior probabilities
     (Q2 uses them to weight the group models). `segment` is the most likely group.
Comparisons on the same matches:
  gmm3_segment  the earlier grouping: GMM on three absolute gaps (|gd38|, |XI rating|, |form|), (k, covariance)
                by minimum BIC over k = 2..6, clusters merged into three types by a fixed rule
  rule_segment  equal thirds (tertiles) of the train gap, no model at all
  rule_mkt20    market |p_H - p_A| in the lowest 20% of train (odds used ONLY for this comparison)
Writes data/processed/segments.parquet and report/tables/cluster_*.csv.
Run: python -m src.clustering
"""
import itertools
import warnings

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

from src.config import (CLASSES, FEATURES_PATH, FOLDS, KEY_FEATURE_PATH, MARKET_PATH, SEGMENTS_PATH,  # noqa: F401
                        TABLES)
from src.evaluate import log_loss
from src.features import GAP_COLS

warnings.filterwarnings("ignore", category=UserWarning)
SEGMENTS = ["even", "middle", "lopsided"]
K_GROUPS = 3
KS = range(1, 7)
COV_1D = ["full", "tied"]   # in one dimension diag and spherical are the same as full
COV_TYPES = ["full", "diag", "tied", "spherical"]
LOPSIDED_SHARE = 0.25       # merge rule of the earlier three-gap grouping
N_INIT = 10
SEED = 0
DEFINITIONS = [("segment", "GMM"), ("rule_segment", "Tertiles of the gap"), ("gmm3_segment", "Earlier 3-gap GMM")]


def load():
    f = pd.read_parquet(FEATURES_PATH)
    mk = pd.read_parquet(MARKET_PATH)[["match_api_id", "p_mkt_H", "p_mkt_D", "p_mkt_A"]]
    d = f.merge(mk, on="match_api_id")
    d["mkt_gap"] = (d.p_mkt_H - d.p_mkt_A).abs()
    return d[d.is_warmup == 0].reset_index(drop=True)


def key_features():
    k = pd.read_csv(KEY_FEATURE_PATH)
    return k[k.chosen].set_index("fold").feature.to_dict()


# ------------------------------------------------------------------ main grouping: 1-D GMM on the key gap
def model_selection(z):
    rows = []
    for k, cov in itertools.product(KS, COV_1D):
        g = GaussianMixture(k, covariance_type=cov, n_init=N_INIT, random_state=SEED).fit(z)
        lab = g.predict(z)
        sil = silhouette_score(z, lab) if len(set(lab)) > 1 else np.nan
        rows.append({"k": k, "cov": cov, "bic": g.bic(z), "silhouette": sil})
    return pd.DataFrame(rows)


def ordered_gmm(z, seed=SEED, n_init=N_INIT):
    g = GaussianMixture(K_GROUPS, covariance_type="full", n_init=n_init, random_state=seed).fit(z)
    return g, np.argsort(g.means_.ravel())


def boundaries(g, order, scaler, gap_max):
    """Gap values where the most likely group changes, on a fine grid (two if the groups are contiguous)."""
    grid = np.linspace(0, gap_max, 4001)
    rank = np.argsort(order)[g.predict(scaler.transform(grid[:, None]))]
    change = np.flatnonzero(np.diff(rank) != 0)
    return grid[change + 1], bool(np.all(np.diff(rank) >= 0))


# ------------------------------------------------------------------ comparison: the earlier 3-gap grouping
def cluster_to_segment(centers, train_labels):
    """Earlier rule: smallest summed gap -> even; from the largest, add clusters to lopsided until >= 25%."""
    k = len(centers)
    order = np.argsort(np.asarray(centers).sum(axis=1))
    shares = np.bincount(train_labels, minlength=k) / len(train_labels)
    seg = {c: "middle" for c in range(k)}
    seg[order[0]] = "even"
    cum = 0.0
    for c in order[::-1]:
        if c == order[0] or cum >= LOPSIDED_SHARE:
            break
        seg[c] = "lopsided"
        cum += shares[c]
    return seg


def earlier_grouping(d, tr_mask):
    sc = StandardScaler().fit(d.loc[tr_mask, GAP_COLS])
    X, X_tr = sc.transform(d[GAP_COLS]), sc.transform(d.loc[tr_mask, GAP_COLS])
    best = min(((k, cov) for k, cov in itertools.product(range(2, 7), COV_TYPES)),
               key=lambda kc: GaussianMixture(kc[0], covariance_type=kc[1], n_init=N_INIT, random_state=SEED)
               .fit(X_tr).bic(X_tr))
    g = GaussianMixture(best[0], covariance_type=best[1], n_init=N_INIT, random_state=SEED).fit(X_tr)
    seg_map = cluster_to_segment(g.means_, g.predict(X_tr))
    return pd.Series(g.predict(X)).map(seg_map).to_numpy(), best


# ------------------------------------------------------------------ one fold
def fit_fold(d, fold, key):
    tr_mask = d.season.isin(fold["train"]).to_numpy()
    gap = d[key].abs().to_numpy()[:, None]
    scaler = StandardScaler().fit(gap[tr_mask])
    z, z_tr = scaler.transform(gap), scaler.transform(gap[tr_mask])

    grid = model_selection(z_tr).assign(fold=fold["fold"])
    g, order = ordered_gmm(z_tr)
    post = g.predict_proba(z)[:, order]
    cuts, contiguous = boundaries(g, order, scaler, gap.max())

    out = d[["match_api_id", "season", "y", "mkt_gap"]].copy()
    out["fold"] = fold["fold"]
    out["key_feature"] = key
    out["gap"] = gap.ravel()
    out["split"] = np.select([tr_mask, d.season == fold["val"], d.season == fold["test"]],
                             ["train", "val", "test"], "unused")
    for j, s in enumerate(SEGMENTS):
        out[f"p_{s}"] = post[:, j]
    out["segment"] = np.array(SEGMENTS)[post.argmax(axis=1)]
    terc = np.quantile(gap[tr_mask], [1 / 3, 2 / 3])
    out["rule_segment"] = np.array(SEGMENTS)[np.searchsorted(terc, gap.ravel(), side="right")]
    out["gmm3_segment"], g3 = earlier_grouping(d, tr_mask)
    out["rule_mkt20"] = (out.mkt_gap <= out.loc[tr_mask, "mkt_gap"].quantile(0.20)).astype(int)

    tr = out[tr_mask]
    sh = tr.segment.value_counts(normalize=True).reindex(SEGMENTS, fill_value=0)
    means = scaler.inverse_transform(g.means_[order]).ravel()
    sds = np.sqrt(g.covariances_.ravel()[order]) * scaler.scale_[0]
    k3 = grid[(grid.k == K_GROUPS) & (grid["cov"] == "full")].iloc[0]
    best = grid.sort_values("bic").iloc[0]
    spec = {"fold": fold["fold"], "key_feature": key, "silhouette_k3": k3.silhouette,
            "bic_k1": grid[(grid.k == 1) & (grid["cov"] == "full")].bic.iloc[0], "bic_k3": k3.bic,
            "bic_best_k": int(best.k), "bic_best_cov": best["cov"], "contiguous": contiguous,
            **{f"cut_{i + 1}": c for i, c in enumerate(cuts)},
            **{f"share_{s}": sh[s] for s in SEGMENTS},
            **{f"n_train_{s}": int((tr.segment == s).sum()) for s in SEGMENTS},
            "earlier_gmm_k": g3[0], "earlier_gmm_cov": g3[1]}
    profile = pd.DataFrame({"fold": fold["fold"], "segment": SEGMENTS, "mean_gap": means, "sd_gap": sds,
                            "weight": g.weights_[order], "train_share": sh.to_numpy()})
    return out.drop(columns=["mkt_gap"]), grid, spec, profile, (z_tr, out.loc[tr_mask, "segment"].to_numpy())


def stability(z_tr, ref_segment, n_seeds=10):
    """Refit the 3-group GMM with 10 seeds (one init each): how often the most likely group agrees."""
    agree, labels = [], []
    for s in range(n_seeds):
        g, order = ordered_gmm(z_tr, seed=s, n_init=1)
        seg = np.array(SEGMENTS)[np.argsort(order)[g.predict(z_tr)]]
        labels.append(seg)
        agree.append((seg == ref_segment).mean())
    ari = [adjusted_rand_score(a, b) for a, b in itertools.combinations(labels, 2)]
    return {"ari_mean": np.mean(ari), "ari_min": np.min(ari),
            "segment_agreement_mean": np.mean(agree), "segment_agreement_min": np.min(agree)}


# ------------------------------------------------------------------ descriptive tables
def wilson(k, n, z=1.96):
    k, n = np.asarray(k, float), np.asarray(n, float)
    p = k / n
    den = 1 + z ** 2 / n
    c = (p + z ** 2 / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / den
    return c - h, c + h


def outcome_table(x, col, sample, definition):
    """Outcome shares per group for one labeling; chi-square test of group x outcome (3 x 3)."""
    tab = pd.crosstab(x[col], x.y).reindex(index=SEGMENTS, columns=CLASSES, fill_value=0)
    chi2, p, _, _ = stats.chi2_contingency(tab[tab.sum(axis=1) > 0])
    rows = []
    for s in SEGMENTS:
        g = x[x[col] == s]
        if len(g) == 0:
            continue
        lo, hi = wilson((g.y == "D").sum(), len(g))
        rows.append({"sample": sample, "definition": definition, "segment": s, "n": len(g), "share": len(g) / len(x),
                     "H": (g.y == "H").mean(), "D": (g.y == "D").mean(), "A": (g.y == "A").mean(),
                     "D_ci_lo": lo, "D_ci_hi": hi, "mkt_D": g.p_mkt_D.mean(), "chi2": chi2, "p_chi2": p})
    return rows


def segment_frequency(lab, fold, seg, col="segment"):
    tv = lab[(lab.fold == fold) & lab.split.isin(["train", "val"]) & (lab[col] == seg)]
    return np.bincount(tv.y.map({c: i for i, c in enumerate(CLASSES)}), minlength=3) / len(tv)


def predictability(lab, mk, col="segment", definition="GMM"):
    """Per group, pooled test seasons: in-group frequency baseline vs market log loss."""
    x = lab[lab.split == "test"].merge(mk, on="match_api_id")
    rows = []
    for s in SEGMENTS:
        g = pd.concat([gg for _, gg in x[x[col] == s].groupby("fold")])
        P_freq = np.vstack([np.tile(segment_frequency(lab, f, s, col), (len(gg), 1)) for f, gg in g.groupby("fold")])
        y = g.y.map({c: i for i, c in enumerate(CLASSES)}).to_numpy()
        ll_f, ll_m = log_loss(P_freq, y), log_loss(g[["p_mkt_H", "p_mkt_D", "p_mkt_A"]].to_numpy(), y)
        rows.append({"definition": definition, "segment": s, "n_test": len(g), "ll_frequency": ll_f, "ll_market": ll_m,
                     "market_skill": 1 - ll_m / ll_f, "ll_uniform": np.log(3)})
    return pd.DataFrame(rows)


def main():
    TABLES.mkdir(parents=True, exist_ok=True)
    d = load()
    keys = key_features()
    mk = d[["match_api_id", "p_mkt_H", "p_mkt_D", "p_mkt_A"]]
    labels, grids, specs, profiles = [], [], [], []
    for fold in FOLDS:
        lab, grid, spec, profile, (z_tr, ref) = fit_fold(d, fold, keys[fold["fold"]])
        spec.update(stability(z_tr, ref))
        labels.append(lab); grids.append(grid); specs.append(spec); profiles.append(profile)
        print(f"  fold {fold['fold']}: key {spec['key_feature']}, shares "
              f"{spec['share_even']:.2f}/{spec['share_middle']:.2f}/{spec['share_lopsided']:.2f}, "
              f"contiguous {spec['contiguous']}, BIC best k={spec['bic_best_k']}", flush=True)

    lab = pd.concat(labels, ignore_index=True)
    lab.to_parquet(SEGMENTS_PATH, index=False)
    specs = pd.DataFrame(specs)
    pd.concat(grids, ignore_index=True).to_csv(TABLES / "cluster_model_selection.csv", index=False)
    specs.to_csv(TABLES / "cluster_fold_specs.csv", index=False)
    prof = pd.concat(profiles, ignore_index=True)
    prof.to_csv(TABLES / "cluster_profiles.csv", index=False)

    # outcome distribution per group: main GMM, tertile rule, earlier 3-gap GMM; in-sample and out-of-sample
    xm = lab.merge(mk, on="match_api_id")
    rows = []
    for sample, x in [("fold-4 train 2009/10-2013/14", xm[(xm.fold == 4) & (xm.split == "train")]),
                      ("pooled test 2012/13-2015/16", xm[xm.split == "test"])]:
        for col, name in DEFINITIONS:
            rows += outcome_table(x, col, sample, name)
    outcomes = pd.DataFrame(rows)
    outcomes.to_csv(TABLES / "cluster_segment_outcomes.csv", index=False)

    t = xm[xm.split == "test"]
    agree = pd.DataFrame([{"comparison": name, "agreement": (t.segment == t[col]).mean(),
                           "ari": adjusted_rand_score(t.segment, t[col])} for col, name in DEFINITIONS[1:]])
    agree.to_csv(TABLES / "cluster_agreement.csv", index=False)

    ev_rows = []
    for name, mask in [("GMM even", t.segment == "even"), ("Tertile even", t.rule_segment == "even"),
                       ("Market closest 20%", t.rule_mkt20 == 1)]:
        g, rest = t[mask], t[~mask]
        lo, hi = wilson((g.y == "D").sum(), len(g))
        _, p, _, _ = stats.chi2_contingency(pd.crosstab(mask, t.y))
        ev_rows.append({"definition": name, "n": len(g), "D": (g.y == "D").mean(), "D_ci_lo": lo, "D_ci_hi": hi,
                        "D_rest": (rest.y == "D").mean(), "mkt_D": g.p_mkt_D.mean(), "p_chi2_vs_rest": p,
                        "overlap_with_gmm_even": (mask & (t.segment == "even")).sum() / (t.segment == "even").sum()})
    pd.DataFrame(ev_rows).to_csv(TABLES / "cluster_even_vs_market.csv", index=False)

    pred = pd.concat([predictability(lab, mk, col, name) for col, name in DEFINITIONS], ignore_index=True)
    pred.to_csv(TABLES / "cluster_predictability.csv", index=False)

    per_season = t.groupby(["fold", "season", "segment"]).agg(
        n=("y", "size"), D=("y", lambda s: (s == "D").mean()), H=("y", lambda s: (s == "H").mean())).reset_index()
    per_season.to_csv(TABLES / "cluster_test_season_outcomes.csv", index=False)
    lab[lab.fold == 4].groupby("season").segment.value_counts(normalize=True).unstack().reindex(columns=SEGMENTS) \
        .to_csv(TABLES / "cluster_segment_share_by_season.csv")

    pd.set_option("display.width", 220)
    print("\nfold specs:\n", specs.round(3).to_string(index=False))
    print("\nprofiles:\n", prof.round(3).to_string(index=False))
    print("\noutcomes per group:\n", outcomes.round(3).to_string(index=False))
    print("\nagreement:\n", agree.round(3).to_string(index=False))
    print("\npredictability:\n", pred.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
