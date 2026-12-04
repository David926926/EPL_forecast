# Technical notes: pipeline, outputs and data decisions

The data is the EPL subset of `database.sqlite`, 2008/09–2015/16. Treat `database.sqlite` as read-only. Every file in `data/processed/` can be rebuilt from it.

## Run

```bash
pip install -r requirements.txt
bash run_all.sh          # run from the repository root, or run the modules below in order (about 20 minutes in total)
```

| Order | Module | Output (`data/processed/` unless noted) |
|---|---|---|
| 1 | `python -m src.build_matches` | `matches.parquet`: 3,040 matches with teams, score, label `y` (H/D/A) and `y_int` (0/1/2), the 22 starters with X/Y coordinates, odds, and per-match XML stats (post-match, so they may only be used lagged). Also `missing_starters.csv`. |
| 2 | `python -m src.features` | `features.parquet`: F1 / F2 / F3 features, the absolute gap features and raw home/away columns |
| 3 | `python -m src.market` | `market.parquet` (`p_mkt_*` consensus, `p_b365_*`, `p_freq_*`, `p_unif_*`) and `baseline_scores.csv` |
| 4 | `python -m src.checks` | Assert-based checkpoints: counts, leakage, and a brute-force recomputation of the 38- and 5-match rolling features and h2h |
| 5 | `python -m src.q1_global` | **Question 1.** 7 models (logit, CART, random forest, LightGBM, XGBoost, MLP, a deeper 32-16 network) x 4 feature sets, trained on all matches and tuned on the whole validation season. Picked on validation seasons 1..k only: `best_single`, `ensemble_top3`, `ensemble_top5` (the final model, `FINAL`). Also the key feature for Question 2 (one-feature logits on validation). Writes `q1_predictions.parquet` (test), `q1_val_predictions.parquet` (val), `report/tables/q1_*.csv`, `figures/q1_*.png` (about 5 minutes) |
| 6 | `python -m src.clustering` | **Question 2, groups.** Three-component GMM on the absolute key feature (`|gd38_diff|` in every fold), fit on each fold's train seasons. `segments.parquet` (one row per fold x match) and `report/tables/cluster_*.csv` |
| 7 | `python -m src.cluster_figures` | `figures/cluster_*.png` |
| 8 | `python -m src.q2_groups` | **Question 2, group models.** Per fold, group and model x feature set, a model trained on that group; every test match predicted globally, by its own group's model, by membership-weighted group models, and by blends with the global model (fixed 0.5, or a weight tuned on validation). `q2_predictions.parquet`, `per_type_predictions.parquet`, `report/tables/q2_groups_*.csv`, `figures/q2_groups_*.png` (about 5 minutes) |
| 9 | `python -m src.q2_hard_matches` | **Question 2, what makes a match hard.** Regression of per-match difficulty (log loss minus the frequency baseline's) on eight pre-match traits, and skill by strength-gap quintile and trait. `report/tables/q2_regression.csv`, `q2_skill_by_group.csv`, `figures/q2_hard_matches.png` |
| 10 | `python -m src.q3_vs_market` | **Question 3.** Gap to the market by trait, stacking (logarithmic opinion pool), disagreement bins, XGBoost + SHAP on the per-match gap, calibration and draw bias. `report/tables/q3_*.csv`, `figures/q3_vs_market.png` |
| 11 | `python -m src.robustness` | Per-season scores, round-block bootstrap, calibration of the key forecasts (`report/tables/robustness_*.csv`, `figures/robustness_*.png`; seconds) |
| 12 | `python -m src.export_dashboard` | `dashboard/data.js` for `dashboard/index.html` |
| 13 | `python -m src.make_output` | `report/all_results.md`: every result table in one file (local only, not tracked in git) |

Optional, not in `run_all.sh`: `python -m src.extra_models` (ordinal logit and a Poisson / Dixon-Coles goals model, per group, scored against the group models of step 8).

**Features** (nested layers, from the most basic to the most situational). F1 player ability: FIFA ratings of the starting XI by position (`gk_diff`, `def_diff`, `mid_diff`, `att_diff`). F2 adds team performance: `gd38_diff` and `sot38_diff` (per-match goal difference and shots on target over each club's last 38 EPL matches, home minus away), plus `home_promoted` and `away_promoted`. F3 adds 5-match form, goal environment, h2h, rest days, season stage and `xi_vs_usual_diff`. T (team performance only, the four F2 additions) is the reverse-order reference, so increments are reported in both directions (F2 vs F1 and F2 vs T).

### Backtest splits

`split` ∈ {train, val, test, unused} comes straight from `config.FOLDS` (`modeling.fold_splits()` / `modeling.load_fold(fold)`), so Question 1 does not depend on the grouping.

### `segments.parquet` (input to `src.q2_groups`)

Each fold's scaler and GMM are fit **only on that fold's train seasons**. The grouping variable is the absolute value of the fold's key feature from `report/tables/q1_key_feature.csv` (the one-feature logit with the lowest mean validation log loss over folds 1..k).
Columns: `key_feature`, `gap` (its absolute value), `split`, `p_even` / `p_middle` / `p_lopsided` (posterior of the three components, ordered by their mean; used as membership weights in Q2), `segment` (most likely group), and comparisons: `rule_segment` (tertiles of the train gap), `gmm3_segment` (the earlier grouping: GMM on `|gd38|`, `|XI rating|`, `|form|` with k and covariance by BIC, clusters merged by the 25% rule) and `rule_mkt20` (market closest 20%; comparison only).

```python
lab = pd.read_parquet("data/processed/segments.parquet")
fold4 = lab[lab.fold == 4]          # groups to use with FOLDS[3]
```

### `q2_predictions.parquet`

One row per (regime, model, layer, fold, match) for the 1,520 test matches. `regime` ∈ {global, hard, soft, blend, blend_hard, tuned, -}; `-` marks the baselines `frequency_all`, `frequency_group` (the group's own train+val outcome shares) and `market`. `segment` is the match's most likely group.

## Using the features

```python
import pandas as pd
from src.features import FEATURE_SETS, GAP_COLS, BINARY_COLS   # FEATURE_SETS["F1"|"F2"|"F3"]
from src.config import FOLDS
from src.evaluate import score_all                               # log_loss / rps / brier
f = pd.read_parquet("data/processed/features.parquet")
mk = pd.read_parquet("data/processed/market.parquet")
df = f.merge(mk[["match_api_id", "p_mkt_H", "p_mkt_D", "p_mkt_A", "p_freq_H", "p_freq_D", "p_freq_A"]], on="match_api_id")
df = df[df.is_warmup == 0]                                       # 2008/09 is warm-up only
```

Odds columns (`p_mkt_*`, `p_b365_*`) are **baselines only**. Never use them as model features or clustering inputs.

## Decisions taken in Steps 1–3 (beyond the plan)

- **Shots on target**: the XML `shoton` events leave out goals, so `sot = XML shoton + goals scored`. The result averages 4.8 per team per match. The raw count is kept as `*_sot_xml`.
- **Missing starters**: 78 matches are each missing 1–2 starter ids (80 ids in total; the list is in `missing_starters.csv`). No goalkeeper is missing. Positional means use the starters that are available. A positional group left empty falls back to that side's XI mean.
- **Positions from Y**: 1 = GK, 3 = DEF, 5–8 = MID, 9–11 = ATT. Each side averages 1 / 4.0 / 4.3 / 1.7 players per group.
- **Player ratings**: each starter gets the latest FIFA `overall_rating` dated **strictly before** the match date.
- **Rolling windows (38 matches for F1, 5 for F2)** stay inside a club's current EPL spell: the current season plus earlier seasons played in the EPL without a break. Earlier spells of returning clubs are dropped as stale. When a promoted club has fewer matches than the window, the empty slots are filled with the per-match average of past promoted clubs in their first season, using earlier seasons only. For goal difference this is about −0.5 to −0.64 per match.
- **h2h**: the home team's average points over the last 5 meetings at either venue. With no meetings, it is set to the warm-up season's mean points per team-match (1.37) and `h2h_missing = 1`.
- **Rest days**: each team's rest is capped at 14 before taking the difference. A team's first match counts as 14.
- **Frequency baseline** for season *s*: H/D/A shares over 2009/10…*s*−1, which is that backtest fold's train + val.
