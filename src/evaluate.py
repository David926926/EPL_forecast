"""Probability scoring rules for H/D/A forecasts. P is (n, 3) in CLASSES order [H, D, A];
y is an int array of class indices (0=H, 1=D, 2=A). All functions return the mean over matches."""
import numpy as np
import pandas as pd

EPS = 1e-15


def _onehot(y, k=3):
    y = np.asarray(y, dtype=int)
    out = np.zeros((len(y), k))
    out[np.arange(len(y)), y] = 1.0
    return out


def log_loss(P, y):
    P = np.clip(np.asarray(P, dtype=float), EPS, 1.0)
    return float(-np.log(P[np.arange(len(P)), np.asarray(y, dtype=int)]).mean())


def brier(P, y):
    return float(((np.asarray(P, dtype=float) - _onehot(y)) ** 2).sum(axis=1).mean())


def rps(P, y):
    """Ranked probability score over the ordered outcomes H > D > A (divided by K-1 = 2)."""
    cp = np.cumsum(np.asarray(P, dtype=float), axis=1)[:, :2]
    co = np.cumsum(_onehot(y), axis=1)[:, :2]
    return float(((cp - co) ** 2).sum(axis=1).mean() / 2)


def score_all(P, y):
    return {"log_loss": log_loss(P, y), "rps": rps(P, y), "brier": brier(P, y), "n": len(y)}


def score_table(df, prob_sets, y_col="y_int", by="season"):
    """prob_sets: {name: [colH, colD, colA]}. Returns long table of scores per group and name."""
    rows = []
    groups = list(df.groupby(by)) + [("ALL", df)] if by else [("ALL", df)]
    for g, d in groups:
        for name, cols in prob_sets.items():
            dd = d.dropna(subset=cols)
            rows.append({by or "group": g, "model": name, **score_all(dd[cols].values, dd[y_col].values)})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ prediction tables
# A prediction table has one row per (match, method) with columns p_H, p_D, p_A and y_int, plus
# segment / model / layer / season. Shared by the Q1-Q3 modules.
P_COLS = ["p_H", "p_D", "p_A"]


def per_match_logloss(p):
    P = p[P_COLS].to_numpy()
    return -np.log(np.clip(P[np.arange(len(P)), p.y_int.to_numpy()], EPS, 1))


def score(preds):
    rows = []
    for (seg, model, layer), g in preds.groupby(["segment", "model", "layer"]):
        for key, gg in [("pooled", g)] + list(g.groupby("season")):
            rows.append({"segment": seg, "model": model, "layer": layer, "season": key,
                         **score_all(gg[P_COLS].to_numpy(), gg.y_int.to_numpy())})
    return pd.DataFrame(rows)


def summary(sc):
    """Relative metrics per segment (pooled test): skill vs the segment's frequency baseline and the share of
    the frequency-to-market gap closed. Needs the 'frequency' and 'market' rows (layer '-') in `sc`."""
    p = sc[sc.season == "pooled"].copy()
    ref = p[p.layer == "-"].pivot(index="segment", columns="model", values="log_loss")
    p["ll_frequency"] = p.segment.map(ref.frequency)
    p["ll_market"] = p.segment.map(ref.market)
    p["skill"] = 1 - p.log_loss / p.ll_frequency
    p["gap_closed"] = (p.ll_frequency - p.log_loss) / (p.ll_frequency - p.ll_market)
    return p
