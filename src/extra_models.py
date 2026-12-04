"""Step 5b: two extra supervised models built around the structure of football outcomes.

Step 5 treats H / D / A as three unordered classes. Two models that use more of the structure:

  ordinal_logit   Ordered (proportional-odds) logistic regression. The outcomes are ordered from the
                  home side's view (H > D > A), so one latent "home advantage" score eta = X b and two
                  cut-points split it into the three outcomes. That is half as many slope parameters
                  as the multinomial logit, and a draw sits *between* a home and an away win by design.
                  L2 penalty with the same C grid as the multinomial logit, so the two are comparable.

  poisson_dc      Goals model (Maher 1982; Dixon & Coles 1997). Two Poisson regressions predict home
                  goals and away goals from the same pre-match features; outcome probabilities come from
                  the implied score matrix (0-10 goals each). The Dixon-Coles rho term adjusts the four
                  low scores (0-0, 1-0, 0-1, 1-1), where independent Poissons get the draw rate wrong.
                  Tuned: the L2 alpha of the Poisson regressions and rho.
                  Note: it learns from goals, i.e. from more information per match than the H/D/A label.

Protocol is identical to Step 5: per match type ("segment" regime), the same four folds, tuning on that
type's val matches by log loss, refit on train+val, one prediction per test match. The new predictions
are scored together with the Step 5 predictions (re-used from per_type_predictions.parquet, not refitted),
with paired bootstrap CIs against the Step 5 multinomial logit, the gd38-only logit and the market.

Writes data/processed/extra_model_predictions.parquet, report/tables/extra_models_*.csv,
figures/extra_models_logloss.png.
Run after src.q2_groups (which writes the per-group predictions): python -m src.extra_models
"""
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import poisson
from sklearn.linear_model import PoissonRegressor
from sklearn.pipeline import make_pipeline

from src import modeling
from src.clustering import SEGMENTS
from src.config import FOLDS, MATCHES_PATH, PROCESSED, TABLES
from src.evaluate import per_match_logloss, score, summary
from src.modeling import ALL_LAYERS, _scaler, load_fold, run
from src.q2_groups import PER_TYPE_PATH as STEP5_PRED

N_BOOT = 2000
from src.cluster_figures import BLUE, INK2, MUTED, ORANGE, AQUA, SEG_NAME, SURFACE, save

PRED_PATH = PROCESSED / "extra_model_predictions.parquet"
NEW_MODELS = ["ordinal_logit", "poisson_dc"]
MAX_GOALS = 10


# ------------------------------------------------------------------ models
class OrdinalLogit:
    """Proportional-odds logit. Classes 0=H, 1=D, 2=A are ordered, so
    P(y <= k) = sigmoid(theta_k - eta), eta = X b, theta_0 < theta_1.
    theta_1 = theta_0 + exp(g) keeps the cut-points ordered. Objective (as in sklearn's LogisticRegression):
    C * sum_i w_i * NLL_i + 0.5 * ||b||^2   (cut-points are not penalised)."""
    name = "ordinal_logit"
    grid = [{"C": c} for c in [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1, 3, 10, 100]]

    @staticmethod
    def _probs(theta0, gap, eta):
        c0 = expit(theta0 - eta)
        c1 = expit(theta0 + np.exp(gap) - eta)
        return np.column_stack([c0, c1 - c0, 1.0 - c1])

    def fit(self, X, y, w, p, X_val=None, y_val=None):
        self.scaler = _scaler(X.columns).fit(X)
        Z = self.scaler.transform(X)
        y = np.asarray(y, dtype=int)
        w = np.asarray(w, dtype=float)
        C, k = p["C"], Z.shape[1]
        rows = np.arange(len(y))

        def objective(params):
            b, theta0, gap = params[:k], params[k], params[k + 1]
            eta = Z @ b
            c0 = expit(theta0 - eta)
            c1 = expit(theta0 + np.exp(gap) - eta)
            P = np.column_stack([c0, c1 - c0, 1.0 - c1])
            pk = np.clip(P[rows, y], 1e-12, 1.0)
            loss = C * np.sum(w * -np.log(pk)) + 0.5 * b @ b
            # analytic gradient. dc/dz = c(1-c) for each cumulative logit c = sigmoid(z)
            d0, d1 = c0 * (1 - c0), c1 * (1 - c1)
            # dP_y / d(theta0), dP_y / d(eta), dP_y / d(gap)
            dth = np.select([y == 0, y == 1], [d0, d1 - d0], -d1)
            deta = -dth
            dgap = np.select([y == 0, y == 1], [np.zeros_like(d1), d1], -d1) * np.exp(gap)
            coef = -C * w / pk
            grad = np.concatenate([Z.T @ (coef * deta) + b, [np.sum(coef * dth)], [np.sum(coef * dgap)]])
            return loss, grad

        # start: b = 0, cut-points at the weighted class shares
        share = np.bincount(y, weights=w, minlength=3) / w.sum()
        cum = np.clip(np.cumsum(share)[:2], 1e-3, 1 - 1e-3)
        t0, t1 = np.log(cum / (1 - cum))
        x0 = np.concatenate([np.zeros(k), [t0], [np.log(max(t1 - t0, 1e-3))]])
        res = minimize(objective, x0, jac=True, method="L-BFGS-B", options={"maxiter": 2000})
        self.coef_, self.theta0_, self.gap_ = res.x[:k], res.x[k], res.x[k + 1]
        self.converged_ = bool(res.success)
        return self

    def predict_proba(self, X):
        eta = self.scaler.transform(X) @ self.coef_
        return self._probs(self.theta0_, self.gap_, eta)


def dixon_coles_outcomes(lam, mu, rho, max_goals=MAX_GOALS):
    """H/D/A probabilities from home rate lam and away rate mu with the Dixon-Coles low-score correction."""
    g = np.arange(max_goals + 1)
    ph = poisson.pmf(g[None, :], lam[:, None])           # (n, G) home goals
    pa = poisson.pmf(g[None, :], mu[:, None])            # (n, G) away goals
    M = ph[:, :, None] * pa[:, None, :]                  # (n, G, G) score matrix [home, away]
    M[:, 0, 0] *= np.maximum(1 - lam * mu * rho, 1e-6)
    M[:, 0, 1] *= np.maximum(1 + lam * rho, 1e-6)
    M[:, 1, 0] *= np.maximum(1 + mu * rho, 1e-6)
    M[:, 1, 1] *= np.maximum(1 - rho, 1e-6)
    home = np.tril(np.ones((max_goals + 1,) * 2), -1)    # home goals > away goals
    P = np.column_stack([(M * home).sum(axis=(1, 2)), np.trace(M, axis1=1, axis2=2), (M * home.T).sum(axis=(1, 2))])
    return P / P.sum(axis=1, keepdims=True)


class PoissonDC:
    """Two Poisson regressions (home goals, away goals) on the same features + Dixon-Coles rho.
    The run() interface only passes the H/D/A label, so goals are looked up by row index in
    PoissonDC.goals, which fit_segment() sets for each fold before calling run()."""
    name = "poisson_dc"
    goals = None
    grid = [{"alpha": a, "rho": r} for a in [0.001, 0.01, 0.1, 1.0] for r in [0.0, -0.05, -0.1, -0.15]]

    def fit(self, X, y, w, p, X_val=None, y_val=None):
        g = PoissonDC.goals.loc[X.index]
        self.rho = p["rho"]
        self.m = []
        for side in ["home_team_goal", "away_team_goal"]:
            m = make_pipeline(_scaler(X.columns), PoissonRegressor(alpha=p["alpha"], max_iter=1000))
            m.fit(X, g[side].to_numpy(), poissonregressor__sample_weight=w)
            self.m.append(m)
        return self

    def predict_proba(self, X):
        lam, mu = (m.predict(X) for m in self.m)
        return dixon_coles_outcomes(lam, mu, self.rho)


# register with the shared runner (joblib workers import this module, so they register too)
modeling.MODELS["ordinal_logit"] = OrdinalLogit
modeling.MODELS["poisson_dc"] = PoissonDC


# ------------------------------------------------------------------ fitting
def fit_segment(segment):
    goals = pd.read_parquet(MATCHES_PATH, columns=["match_api_id", "home_team_goal", "away_team_goal"])
    preds, metas = [], []
    for fold in FOLDS:
        d = load_fold(fold, groups=True).merge(goals, on="match_api_id", how="left").reset_index(drop=True)
        assert d[["home_team_goal", "away_team_goal"]].notna().all().all()
        PoissonDC.goals = d[["home_team_goal", "away_team_goal"]]
        for model in NEW_MODELS:
            for layer in ALL_LAYERS:
                t0 = time.time()
                pred, meta, m = run(d, model, layer, "segment", segment)
                preds.append(pred.assign(fold=fold["fold"], segment=segment, model=model, layer=layer))
                metas.append({"fold": fold["fold"], **meta, "secs": time.time() - t0,
                              "converged": getattr(m, "converged_", None)})
    return pd.concat(preds, ignore_index=True), pd.DataFrame(metas)


def fit_all():
    out = Parallel(n_jobs=len(SEGMENTS))(delayed(fit_segment)(s) for s in SEGMENTS)
    return pd.concat([p for p, _ in out], ignore_index=True), pd.concat([m for _, m in out], ignore_index=True)


# ------------------------------------------------------------------ comparison
def bootstrap(preds):
    """Paired match-level bootstrap within each type: each new model vs the Step 5 multinomial logit on the
    same feature set, vs the gd38-only logit and vs the market. Negative diff = new model is better."""
    rows = []
    for seg, gs in preds.groupby("segment"):
        keyed = {(m, l): g.sort_values(["fold", "match_api_id"]) for (m, l), g in gs.groupby(["model", "layer"])}
        ll = {k: per_match_logloss(g) for k, g in keyed.items()}
        n = len(next(iter(ll.values())))
        idx = np.random.default_rng(0).integers(0, n, size=(N_BOOT, n))
        for m in NEW_MODELS:
            for l in ALL_LAYERS:
                for ref, label in [(("logit", l), f"vs logit {l}"), (("strength_baseline", "-"), "vs gd38-only logit"),
                                   (("market", "-"), "vs market")]:
                    diff = ll[(m, l)] - ll[ref]
                    boots = diff[idx].mean(axis=1)
                    rows.append({"segment": seg, "model": m, "layer": l, "contrast": label, "diff": diff.mean(),
                                 "ci_lo": np.percentile(boots, 2.5), "ci_hi": np.percentile(boots, 97.5),
                                 "p_better": (boots < 0).mean(), "n": n})
    return pd.DataFrame(rows)


def fig_logloss(sm):
    """Log loss per type: Step 5 logit vs the two new models on every feature set, with reference lines."""
    show = [("logit", "multinomial logit (Step 5)", BLUE, "o"), ("ordinal_logit", "ordinal logit", ORANGE, "s"),
            ("poisson_dc", "Poisson + Dixon-Coles", AQUA, "D")]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    x = np.arange(len(ALL_LAYERS))
    for ax, seg in zip(axes, SEGMENTS):
        q = sm[sm.segment == seg]
        ref = q[q.layer == "-"].set_index("model").log_loss
        for name, ls, lab in [("frequency", (0, (1, 2)), "frequency"), ("strength_baseline", (0, (5, 3)), "gd38-only"),
                              ("market", "-", "market")]:
            ax.axhline(ref[name], color=INK2 if name == "market" else MUTED, lw=1.2, ls=ls)
            ax.text(len(ALL_LAYERS) - 0.55, ref[name], f"{lab} {ref[name]:.3f}", ha="right", fontsize=7.5, color=INK2,
                    va="top" if name == "strength_baseline" else "bottom")   # frequency and gd38-only can sit close
        for i, (m, lab, col, mk) in enumerate(show):
            v = q[q.model == m].set_index("layer").log_loss.reindex(ALL_LAYERS)
            ax.plot(x + (i - 1) * 0.08, v, mk, color=col, ms=7, mec=SURFACE, mew=1.3, ls="none", label=lab)
        ax.set_xticks(x, ["F1 ratings", "F1+F2", "F1+F2+F3", "T (team only)"])
        ax.set_xlim(-0.4, len(ALL_LAYERS) - 0.5)
        ax.set_title(f"{SEG_NAME[seg]} (test n={int(q.n.iloc[0])})")
    axes[0].set_ylabel("Log loss (lower is better)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, fontsize=8, ncol=3, loc="upper left", bbox_to_anchor=(0.01, 0.93))
    fig.suptitle("Extra models vs the Step 5 logit, per type, pooled test seasons 2012/13–2015/16 "
                 "(each panel has its own y-axis)", x=0.01, ha="left", fontweight="bold", fontsize=11, y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.88])
    save(fig, "extra_models_logloss.png")


def main():
    t0 = time.time()
    new, meta = fit_all()
    new.to_parquet(PRED_PATH, index=False)
    meta.to_csv(TABLES / "extra_models_tuning.csv", index=False)

    step5 = pd.read_parquet(STEP5_PRED)
    preds = pd.concat([step5, new], ignore_index=True)
    sc = score(preds)
    sm = summary(sc)
    sm.to_csv(TABLES / "extra_models_summary.csv", index=False)
    bs = bootstrap(preds)
    bs.to_csv(TABLES / "extra_models_bootstrap.csv", index=False)
    fig_logloss(sm)

    # overall (all 1,520 test matches): concatenate the three types
    overall = score(preds.assign(segment="all"))
    overall = overall[overall.season == "pooled"].sort_values("log_loss")
    overall.to_csv(TABLES / "extra_models_overall.csv", index=False)

    pd.set_option("display.width", 220)
    print("\noverall, all test matches (top 15):\n",
          overall[["model", "layer", "log_loss", "rps", "brier", "n"]].head(15).round(4).to_string(index=False))
    for seg in SEGMENTS:
        q = sm[(sm.segment == seg) & sm.model.isin(["logit", "strength_baseline", "market", "frequency"] + NEW_MODELS)]
        print(f"\n=== {seg} ===\n", q.sort_values("log_loss")[["model", "layer", "log_loss", "skill", "gap_closed"]]
              .round(4).to_string(index=False))
    print("\nbootstrap (negative diff = new model better):\n",
          bs[["segment", "model", "layer", "contrast", "diff", "ci_lo", "ci_hi"]].round(4).to_string(index=False))
    if meta.converged.notna().any() and not meta.converged.dropna().all():
        print("\nWARNING: some ordinal-logit fits did not converge:\n", meta[meta.converged == False])
    print(f"\ndone in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    # call main through the importable module, not __main__, so joblib workers import src.extra_models
    # (and with it the model registration above) instead of unpickling this script's functions by value
    from src.extra_models import main as _main
    _main()
