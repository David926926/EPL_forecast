"""Shared model code: train -> tune on val -> refit on train+val -> predict test, for Q1 and Q2.

Backtest splits come straight from config.FOLDS (train / val / test seasons); they do not depend on the
match groups, so Q1 runs before the grouping. `fit_predict` takes two row masks:
  tr  the rows a model learns from while tuning (e.g. all train matches, or one group's train matches)
  va  the rows used to choose the hyper-parameters by log loss (all val matches, or one group's)
The model is then refit on tr | va with the chosen settings and predicts EVERY test match once. It also
returns predictions for EVERY val match from the train-only fit with the chosen settings, which Q2 uses
to choose the blend weight on the validation season.
"""
import itertools
import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
import xgboost as xgb

from src.config import FEATURES_PATH, FOLDS, MARKET_PATH, SEGMENTS_PATH
from src.evaluate import P_COLS, log_loss
from src.features import BINARY_COLS, FEATURE_SETS

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
FEATURE_SETS = {"Strength": ["gd38_diff"], **FEATURE_SETS}
SEED = 0
MODEL_ORDER = ["logit", "cart", "random_forest", "lightgbm", "xgboost", "mlp", "deep_mlp"]
LAYERS = ["F1", "F2", "F3"]          # nested layers
ALL_LAYERS = LAYERS + ["T"]           # + reverse-order reference (team performance only)
LAYER_LABEL = {"F1": "F1", "F2": "F1+F2", "F3": "F1+F2+F3", "T": "T"}
INCREMENTS = [("F2", "F1", "F2 vs F1"), ("F3", "F2", "F3 vs F2"), ("F2", "T", "F2 vs T")]
GROUP_COLS = ["segment", "p_even", "p_middle", "p_lopsided"]


def _split(season, fold):
    return np.select([season.isin(fold["train"]), season.eq(fold["val"]), season.eq(fold["test"])],
                     ["train", "val", "test"], "unused")


def fold_splits():
    """Long table (fold, match_api_id, season, split) for every non-warm-up match, from config.FOLDS."""
    f = pd.read_parquet(FEATURES_PATH, columns=["match_api_id", "season", "is_warmup"])
    f = f[f.is_warmup == 0]
    return pd.concat([pd.DataFrame({"fold": fold["fold"], "match_api_id": f.match_api_id.to_numpy(),
                                    "season": f.season.to_numpy(), "split": _split(f.season, fold)})
                      for fold in FOLDS], ignore_index=True)


def load_fold(fold, groups=False):
    """Features + market odds (baseline only) + this fold's split; with groups=True also the fold's match
    groups from src.clustering (segment and membership p_even / p_middle / p_lopsided)."""
    f = pd.read_parquet(FEATURES_PATH)
    f = f[f.is_warmup == 0]
    mk = pd.read_parquet(MARKET_PATH)[["match_api_id", "p_mkt_H", "p_mkt_D", "p_mkt_A"]]
    d = f.merge(mk, on="match_api_id")
    d["split"] = _split(d.season, fold)
    if groups:
        lab = pd.read_parquet(SEGMENTS_PATH)
        d = d.merge(lab[lab.fold == fold["fold"]][["match_api_id"] + GROUP_COLS], on="match_api_id")
    return d.reset_index(drop=True)


# ------------------------------------------------------------------ models
def _scaler(cols):
    cont = [c for c in cols if c not in BINARY_COLS]
    binr = [c for c in cols if c in BINARY_COLS]
    return ColumnTransformer([("num", StandardScaler(), cont), ("bin", "passthrough", binr)])


class LR:
    name = "logit"
    grid = [{"C": c} for c in [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1, 3, 10, 100]]

    def fit(self, X, y, w, p, X_val=None, y_val=None):
        self.m = make_pipeline(_scaler(X.columns), LogisticRegression(C=p["C"], max_iter=5000))
        self.m.fit(X, y, logisticregression__sample_weight=w)
        return self

    def predict_proba(self, X):
        return self.m.predict_proba(X)


class RF:
    """Random forest + sigmoid calibration (5-fold internal CV, so it works after the train+val refit)."""
    name = "random_forest"
    grid = [{"max_depth": d, "min_samples_leaf": l} for d, l in itertools.product([3, 5, 8], [20, 50])]

    def fit(self, X, y, w, p, X_val=None, y_val=None):
        rf = RandomForestClassifier(n_estimators=300, max_depth=p["max_depth"], min_samples_leaf=p["min_samples_leaf"],
                                    max_features="sqrt", n_jobs=-1, random_state=SEED)
        self.m = CalibratedClassifierCV(rf, method="sigmoid", cv=5).fit(X, y, sample_weight=w)
        return self

    def predict_proba(self, X):
        return self.m.predict_proba(X)


class LGBM:
    """Early stopping on val picks the number of rounds; the refit on train+val reuses it."""
    name = "lightgbm"
    grid = [{"num_leaves": n, "min_data_in_leaf": m, "lambda_l2": l}
            for n, m, l in itertools.product([4, 8, 15], [30, 60], [1.0, 10.0])]
    base = {"objective": "multiclass", "num_class": 3, "learning_rate": 0.02, "feature_fraction": 0.8,
            "verbose": -1, "seed": SEED, "deterministic": True, "num_threads": 4}

    def fit(self, X, y, w, p, X_val=None, y_val=None):
        params = {**self.base, **{k: v for k, v in p.items() if k != "n_rounds"}}
        dtr = lgb.Dataset(X, y, weight=w)
        if X_val is not None:
            dva = lgb.Dataset(X_val, y_val, reference=dtr)
            self.m = lgb.train(params, dtr, num_boost_round=3000, valid_sets=[dva],
                               callbacks=[lgb.early_stopping(100, verbose=False)])
            self.n_rounds = self.m.best_iteration
        else:
            self.m = lgb.train(params, dtr, num_boost_round=p["n_rounds"])
            self.n_rounds = p["n_rounds"]
        return self

    def predict_proba(self, X):
        return self.m.predict(X, num_iteration=self.n_rounds)


class MLP:
    """One hidden layer (16), L2 weight decay; lbfgs instead of early stopping because the even-group
    val split is too small to carve out an extra stopping set. Probabilities averaged over 5 seeds.
    (All training rows have weight 1; sklearn's MLP takes no sample weights.)"""
    name = "mlp"
    grid = [{"alpha": a} for a in [0.1, 1.0, 3.0, 10.0, 30.0]]

    def fit(self, X, y, w, p, X_val=None, y_val=None):
        self.ms = []
        for s in range(5):
            m = make_pipeline(_scaler(X.columns), MLPClassifier((16,), alpha=p["alpha"], solver="lbfgs",
                                                                  max_iter=2000, random_state=s))
            self.ms.append(m.fit(X, y))
        return self

    def predict_proba(self, X):
        return np.mean([m.predict_proba(X) for m in self.ms], axis=0)


class CART:
    """A single decision tree (the base learner that random forest and boosting combine).
    Leaf frequencies are Laplace-smoothed ((count + 1) / (n + 3)) so no outcome gets probability 0."""
    name = "cart"
    grid = [{"max_depth": d, "min_samples_leaf": l} for d, l in itertools.product([2, 3, 4, 6], [20, 50, 100])]

    def fit(self, X, y, w, p, X_val=None, y_val=None):
        self.m = DecisionTreeClassifier(max_depth=p["max_depth"], min_samples_leaf=p["min_samples_leaf"],
                                        random_state=SEED)
        self.m.fit(X, y, sample_weight=w)
        return self

    def predict_proba(self, X):
        full = np.zeros((len(X), 3))
        full[:, self.m.classes_] = self.m.predict_proba(X)
        n = self.m.tree_.weighted_n_node_samples[self.m.apply(X)][:, None]
        return (full * n + 1) / (n + 3)


class XGB:
    """XGBoost; like LGBM, early stopping on val picks the number of rounds and the refit reuses it."""
    name = "xgboost"
    grid = [{"max_depth": d, "min_child_weight": m, "reg_lambda": l}
            for d, m, l in itertools.product([2, 3, 4], [5, 20], [1.0, 10.0])]
    base = {"objective": "multi:softprob", "learning_rate": 0.02, "subsample": 0.8, "colsample_bytree": 0.8,
            "tree_method": "hist", "n_jobs": 4, "random_state": SEED, "eval_metric": "mlogloss"}

    def fit(self, X, y, w, p, X_val=None, y_val=None):
        params = {**self.base, **{k: v for k, v in p.items() if k != "n_rounds"}}
        if X_val is not None:
            self.m = xgb.XGBClassifier(n_estimators=3000, early_stopping_rounds=100, **params)
            self.m.fit(X, y, sample_weight=w, eval_set=[(X_val, y_val)], verbose=False)
            self.n_rounds = self.m.best_iteration + 1
        else:
            self.n_rounds = p["n_rounds"]
            self.m = xgb.XGBClassifier(n_estimators=self.n_rounds, **params)
            self.m.fit(X, y, sample_weight=w, verbose=False)
        return self

    def predict_proba(self, X):
        return self.m.predict_proba(X)


class DeepMLP:
    """Deeper neural network for Q1: two hidden layers (32, 16), ReLU, L2 weight decay tuned on val;
    lbfgs; probabilities averaged over 5 seeds (same reasons as MLP above)."""
    name = "deep_mlp"
    grid = [{"alpha": a} for a in [1.0, 3.0, 10.0, 30.0, 100.0]]

    def fit(self, X, y, w, p, X_val=None, y_val=None):
        self.ms = []
        for s in range(5):
            m = make_pipeline(_scaler(X.columns), MLPClassifier((32, 16), alpha=p["alpha"], solver="lbfgs",
                                                                  max_iter=3000, random_state=s))
            self.ms.append(m.fit(X, y))
        return self

    def predict_proba(self, X):
        return np.mean([m.predict_proba(X) for m in self.ms], axis=0)


MODELS = {"logit": LR, "cart": CART, "random_forest": RF, "lightgbm": LGBM, "xgboost": XGB, "mlp": MLP,
          "deep_mlp": DeepMLP}


# ------------------------------------------------------------------ one run
def _frame(rows, P):
    out = rows[["match_api_id", "season", "y_int"]].copy()
    out[P_COLS] = P
    return out


def fit_predict(d, model_name, cols, tr, va):
    """Tune on rows `va` (models fit on rows `tr`), refit on tr | va, predict every val and test match."""
    Model = MODELS[model_name]
    T, V = d[tr], d[va]
    best, best_loss, best_m, best_extra = None, np.inf, None, {}
    for p in Model.grid:
        m = Model().fit(T[cols], T.y_int.to_numpy(), np.ones(len(T)), p, V[cols], V.y_int.to_numpy())
        loss = log_loss(m.predict_proba(V[cols]), V.y_int)
        if loss < best_loss:
            best, best_loss, best_m = p, loss, m
            best_extra = {"n_rounds": m.n_rounds} if hasattr(m, "n_rounds") else {}
    final_p = {**best, **best_extra}
    all_val, all_test = d[d.split == "val"], d[d.split == "test"]
    pred_val = _frame(all_val, best_m.predict_proba(all_val[cols]))
    trva = d[tr | va]
    m = Model().fit(trva[cols], trva.y_int.to_numpy(), np.ones(len(trva)), final_p)
    pred_test = _frame(all_test, m.predict_proba(all_test[cols]))
    meta = {"params": str(final_p), "val_log_loss": best_loss, "n_train": len(trva), "n_val": len(V)}
    return pred_val, pred_test, meta, m


def run(d, model_name, layer, regime, segment):
    """Per-group run (used by src.extra_models): learn from and tune on the matches of `segment` only
    ("all" = every match) and return the predictions for that group's test matches."""
    if regime != "segment":
        raise ValueError(regime)
    in_seg = np.ones(len(d), bool) if segment == "all" else (d.segment == segment).to_numpy()
    _, pred, meta, m = fit_predict(d, model_name, FEATURE_SETS[layer], (d.split == "train").to_numpy() & in_seg,
                                   (d.split == "val").to_numpy() & in_seg)
    pred = pred[in_seg[(d.split == "test").to_numpy()]]
    return pred, {"model": model_name, "layer": layer, "regime": regime, "segment": segment, **meta}, m


def baselines(d, segment="all"):
    """Frequency (train+val outcome shares of the group) and market predictions on the group's test matches."""
    in_seg = d.split.notna() if segment == "all" else d.segment == segment
    trva = d[d.split.isin(["train", "val"]) & in_seg]
    te = d[(d.split == "test") & in_seg]
    freq = np.bincount(trva.y_int, minlength=3) / len(trva)
    return [("frequency", _frame(te, np.tile(freq, (len(te), 1)))),
            ("market", _frame(te, te[["p_mkt_H", "p_mkt_D", "p_mkt_A"]].to_numpy()))]
