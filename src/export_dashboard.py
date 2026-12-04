"""Export the Q1-Q3 results and per-match forecasts for the standalone dashboard (dashboard/index.html).

Writes dashboard/data.js, which sets window.DASH_DATA = {dataset id: [rows...]}. A .js file (not .json) so the
page also works when opened straight from disk, without a web server.
Run after src.q3_vs_market: python -m src.export_dashboard
"""
import json

import numpy as np
import pandas as pd

from src.config import PROCESSED, ROOT

T = ROOT / "report" / "tables"
P = PROCESSED
OUT = ROOT / "dashboard" / "data.js"
DATA = {}

MODEL = {"logit": "Logistic regression", "cart": "Decision tree", "random_forest": "Random forest",
         "lightgbm": "LightGBM", "xgboost": "XGBoost", "mlp": "Neural network (MLP)", "deep_mlp": "Deeper neural network",
         "strength_baseline": "Logistic regression", "best_single": "Best single model", "ensemble_top3": "Ensemble of top 3 models",
         "ensemble_top5": "Ensemble of top 5 models", "frequency": "Frequency baseline", "market": "Betting market"}
FEAT = {"F1": "Ratings", "F2": "Ratings + team", "F3": "Ratings + team + form", "T": "Team only", "-": ""}


def dump(name, rows, inputs=None):
    DATA[name.replace(".json", "")] = json.loads(pd.DataFrame(rows).to_json(orient="records"))


# Q1
s = pd.read_csv(T / "q1_summary.csv")
s["id"] = s.model + "_" + s.layer.str.replace("-", "base")
s["method"] = s.model.map(MODEL)
s["features"] = s.layer.map(FEAT)
s.loc[s.model == "strength_baseline", "features"] = "Goal-difference gap only"
s["role"] = ""
s.loc[s.model == "best_single", "role"] = "Best single model on validation"
s.loc[s.model == "best_single", "features"] = "Picked per test season"
s.loc[s.model == "ensemble_top5", "role"] = "Final model"
s.loc[s.model == "ensemble_top3", "role"] = "Ensemble"
s.loc[s.model.isin(["frequency", "market"]), "role"] = "Reference"
dump("q1_models.json", s[["id", "method", "features", "role", "log_loss", "gap_closed", "accuracy", "n"]]
     .round({"log_loss": 4, "gap_closed": 4, "accuracy": 4}), "report/tables/q1_summary.csv")

b = pd.read_csv(T / "q1_bootstrap.csv")
lab = {("F2", "F1"): "Add team performance to ratings", ("F3", "F2"): "Add form and context",
       ("F2", "T"): "Add ratings to team performance"}
rows = []
for _, r in b[b.kind == "layer_increment"].iterrows():
    ma, la = r.a.split(" ")
    lb = r.b.split(" ")[1]
    rows.append({"id": f"{ma}_{la}_vs_{lb}", "method": MODEL[ma], "step": lab[(la, lb)], "change": round(r["diff"], 4),
                 "ci_lo": round(r.ci_lo, 4), "ci_hi": round(r.ci_hi, 4),
                 "verdict": "Helps" if r.ci_hi < 0 else ("Hurts" if r.ci_lo > 0 else "No clear change")})
dump("q1_layers.json", rows, "report/tables/q1_bootstrap.csv")
e = b[(b.kind == "vs_best") & b.a.str.startswith("ensemble")]
dump("q1_ensemble.json", [{"id": r.a.split(" ")[0], "method": MODEL[r.a.split(" ")[0]], "change_vs_best_single": round(r.diff, 4),
                           "ci_lo": round(r.ci_lo, 4), "ci_hi": round(r.ci_hi, 4),
                           "verdict": "Better" if r.ci_hi < 0 else ("Worse" if r.ci_lo > 0 else "No clear change")}
                          for r in e.itertuples()], "report/tables/q1_bootstrap.csv (vs best single model)")

# Q2: three groups from the mixture on the key feature, and group models vs one global model
GROUP = {"all": "All matches", "even": "Even", "middle": "Middle", "lopsided": "Lopsided"}
pr = pd.read_csv(T / "q2_groups_predictability.csv")
pr["label"] = pr.segment.map(GROUP)
dump("q2_groups.json", pr[["segment", "label", "n", "draw_rate", "skill_market", "skill_market_lo", "skill_market_hi",
                           "skill_model", "skill_model_lo", "skill_model_hi", "gap_closed_model"]].round(4),
     "report/tables/q2_groups_predictability.csv")
fs = pd.read_csv(T / "cluster_fold_specs.csv")
dump("q2_cuts.json", [{"cut_1": round(fs.cut_1.mean(), 2), "cut_2": round(fs.cut_2.mean(), 2)}], "report/tables/cluster_fold_specs.csv")
WAY = {"global": "One global model", "hard": "Own group's model", "soft": "Group models weighted by membership",
       "blend": "Even mix of global and group models", "tuned": "Mix with weight tuned on validation"}
su = pd.read_csv(T / "q2_groups_summary.csv")
su = su[(su.model == "ensemble_top5") & su.regime.isin(WAY)][["regime", "segment", "n", "log_loss"]]
bs = pd.read_csv(T / "q2_groups_bootstrap.csv")
bs = bs[(bs.model == "ensemble_top5") & (bs.b == "global")].rename(columns={"a": "regime"})[["regime", "segment", "diff", "ci_lo", "ci_hi"]]
rg = su.merge(bs, on=["regime", "segment"], how="left")
rg["id"] = rg.regime + "_" + rg.segment
rg["way"] = rg.regime.map(WAY)
rg["group"] = rg.segment.map(GROUP)
rg["verdict"] = ["" if pd.isna(lo) else "Worse" if lo > 0 else ("Better" if hi < 0 else "No clear change")
                 for lo, hi in zip(rg.ci_lo, rg.ci_hi)]
dump("q2_regimes.json", rg[["id", "regime", "way", "segment", "group", "n", "log_loss", "diff", "ci_lo", "ci_hi", "verdict"]].round(4),
     "report/tables/q2_groups_summary.csv, q2_groups_bootstrap.csv (final model vs global)")

# Q2: finer detail, five bins of the strength gap (quintiles) and other traits
sk = pd.read_csv(T / "q2_skill_by_group.csv")
cols = ["group", "matches", "draw", "skill_market", "skill_market_lo", "skill_market_hi", "skill_model", "skill_model_lo", "skill_model_hi"]
q = sk[sk.trait == "strength gap"][cols].copy()
BIN = {"Gap Q1": "Gap bin 1 · closest", "Gap Q2": "Gap bin 2", "Gap Q3": "Gap bin 3", "Gap Q4": "Gap bin 4", "Gap Q5": "Gap bin 5 · widest"}
q["label"] = q.group.map(BIN)
dump("q2_quintiles.json", q.round(4), "report/tables/q2_skill_by_group.csv")
dump("q2_traits.json", sk[sk.trait != "strength gap"][["trait"] + cols].round(4), "report/tables/q2_skill_by_group.csv")
reg = pd.read_csv(T / "q2_regression.csv")
reg["id"] = reg.forecaster + "_" + reg.trait
dump("q2_regression.json", reg[["id", "forecaster", "trait", "label", "effect", "ci_lo", "ci_hi", "significant", "r2"]].round(4),
     "report/tables/q2_regression.csv")

# Q3
g = pd.read_csv(T / "q3_gap.csv")
g["id"] = (g.trait + "_" + g.group).str.replace(" ", "_")
g["group"] = g.group.replace(BIN)  # "Gap Q1" reads like Question 1
g["verdict"] = ["Market better" if lo > 0 else ("Model better" if hi < 0 else "No clear difference") for lo, hi in zip(g.ci_lo, g.ci_hi)]
dump("q3_gap.json", g[["id", "trait", "group", "matches", "ll_model", "ll_market", "gap", "ci_lo", "ci_hi", "verdict"]].round(4),
     "report/tables/q3_gap.csv")
st = pd.read_csv(T / "q3_stack.csv")
w = pd.read_csv(T / "q3_stack_weights.csv")
rows = [{"id": "pool_vs_market", "item": "Model + market combined, vs market alone", "value": r.change, "ci_lo": r.ci_lo, "ci_hi": r.ci_hi}
        for r in st[st["compare"] == "pool vs market"].itertuples()]
rows += [{"id": f"weight_{r.weight}", "item": f"Weight on the {r.weight}", "value": r.value, "ci_lo": r.ci_lo, "ci_hi": r.ci_hi}
         for r in w.itertuples()]
dump("q3_stack.json", pd.DataFrame(rows).round(4), "report/tables/q3_stack.csv, q3_stack_weights.csv")
dg = pd.read_csv(T / "q3_disagree.csv")
dg["id"] = dg.outcome + "_" + dg.bin.astype(str)
dump("q3_disagree.json", dg.round(4), "report/tables/q3_disagree.csv")
db = pd.read_csv(T / "q3_draw_bias.csv")
dump("q3_draw_bias.json", db.round(4), "report/tables/q3_draw_bias.csv")
sh = pd.read_csv(T / "q3_shap.csv").head(8)
fit = pd.read_csv(T / "q3_shap_fit.csv").iloc[0]
NAMES = {"disagreement": "How much model and market disagree", "season_stage": "Later in the season",
         "goal_env": "Goals in recent matches", "form_sot_diff": "Recent shots-on-target gap",
         "abs_xi_rating_diff": "Rating gap (size)", "xi_vs_usual_diff": "Line-up vs usual line-up",
         "mid_diff": "Midfield rating gap", "sot38_diff": "38-match shots-on-target gap", "gd38_diff": "38-match goal-difference gap",
         "market_draw_prob": "Market's draw probability", "form_gd_diff": "Recent goal-difference gap", "rest_diff": "Rest-day gap"}
sh["label"] = sh.feature.map(NAMES).fillna(sh.feature)
sh["oof_r2"] = fit.oof_r2
dump("q3_shap.json", sh.round(4), "report/tables/q3_shap.csv, q3_shap_fit.csv")

# Matches: the final model's probabilities
q1 = pd.read_parquet(P / "q1_predictions.parquet")
ens = q1[q1.model == "ensemble_top5"][["fold", "match_api_id", "p_H", "p_D", "p_A"]]
seg = pd.read_parquet(P / "segments.parquet")
seg = seg[seg.split == "test"][["fold", "match_api_id", "segment"]]
mt = pd.read_parquet(P / "matches.parquet")[["match_api_id", "season", "date", "home_team", "away_team", "home_team_goal", "away_team_goal", "y"]]
mkt = pd.read_parquet(P / "market.parquet")[["match_api_id", "p_mkt_H", "p_mkt_D", "p_mkt_A"]]
d = ens.merge(seg, on=["fold", "match_api_id"]).merge(mt, on="match_api_id").merge(mkt, on="match_api_id")
assert len(d) == 1520
d = d.sort_values(["date", "match_api_id"])
d["season"] = d.season.str.replace(r"^(\d{4})/\d{2}(\d{2})$", r"\1/\2", regex=True)
out = pd.DataFrame({
    "match_id": d.match_api_id.astype(str), "season": d.season, "date": pd.to_datetime(d.date).dt.strftime("%Y-%m-%d"),
    "home": d.home_team, "away": d.away_team, "score": d.home_team_goal.astype(str) + "–" + d.away_team_goal.astype(str),
    "result": d.y, "group": d.segment.map(GROUP),
    "model_home": d.p_H.round(3), "model_draw": d.p_D.round(3), "model_away": d.p_A.round(3),
    "market_home": d.p_mkt_H.round(3), "market_draw": d.p_mkt_D.round(3), "market_away": d.p_mkt_A.round(3)})
dump("matches.json", out, "data/processed/q1_predictions.parquet (ensemble_top5), segments, matches, market")

# ---- Team form: both sides' pre-match stats for each test match, with percentiles among all team-matches
f = pd.read_parquet(P / "features.parquet")
f = f[f.is_warmup == 0]
AXES = {"gd38": "r38_gd", "sot38": "r38_sot", "pts5": "form_pts", "gd5": "form_gd", "rating": "xi_rating"}
rows = {"match_id": out.match_id.tolist()}
ft = f.set_index(f.match_api_id.astype(str)).loc[out.match_id]
for key, col in AXES.items():
    pool = np.sort(np.concatenate([f[f"home_{col}"].to_numpy(), f[f"away_{col}"].to_numpy()]))
    for side in ["home", "away"]:
        v = ft[f"{side}_{col}"].to_numpy()
        rows[f"{side}_{key}"] = np.round(v, 2)
        rows[f"{side}_{key}_pct"] = np.round(np.searchsorted(pool, v, side="right") / len(pool), 3)
dump("team_form.json", pd.DataFrame(rows))


OUT.parent.mkdir(exist_ok=True)
OUT.write_text("window.DASH_DATA = " + json.dumps(DATA, ensure_ascii=False, separators=(",", ":")) + ";\n")
print(f"wrote {OUT} ({OUT.stat().st_size // 1024} KB): " + ", ".join(f"{k} {len(v)}" for k, v in DATA.items()))
