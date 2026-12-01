# Predicting Premier League Match Outcomes

We predict home win / draw / away win for English Premier League matches using only data available before kick-off. Then we find which matches are hardest to predict, and where our model falls short of the bookmakers.

*Columbia University · Data Analysis and Machine Learning (DAML) · Group 8*

## Table of Contents

- [Research Questions](#research-questions)
- [Results](#results)
- [Repository Structure](#repository-structure)
- [Installation](#installation)
- [Data](#data)
- [Reproducing the Results](#reproducing-the-results)
- [Dashboard](#dashboard)
- [Methodology](#methodology)
- [Documentation](#documentation)
- [Acknowledgments](#acknowledgments)

## Research Questions

1. **How well can pre-match data predict match outcomes?** We compare machine-learning models, neural networks and ensembles across four feature sets.
2. **Which matches are hardest to predict, and why?** We look at which pre-match traits make a match hard, using a regression and a strength-gap breakdown.
3. **Where and why does our model fall short of the bookmakers?** We compare our best model with the betting market match by match.

Data: 3,040 matches from 2008/09 to 2015/16. We test on four seasons (2012/13–2015/16, 1,520 matches). Bookmaker odds are used only for comparison, never as a model input.

## Results

We score forecasts with **log loss** (lower is better). Guessing 1/3 for every outcome gives 1.099. *Gap closed* shows how far a model gets from the frequency baseline (0%) to the betting market (100%).

### Question 1: how well can we predict?

All 1,520 test matches:

| Method | Log loss | Gap closed | Accuracy |
|---|---|---|---|
| Frequency baseline (past outcome shares) | 1.0735 | 0% | 44.3% |
| Player ratings only (best model) | 1.0028 | 72% | 50.3% |
| Decision tree (best feature set) | 1.0042 | 71% | 52.2% |
| Logistic regression on goal-difference gap only | 0.9874 | 88% | 52.6% |
| Best single model on validation (neural network, ratings + team performance) | 0.9900 | 85% | 51.3% |
| Ensemble: average of top 3 models | 0.9875 | 88% | 51.6% |
| **Ensemble: average of top 5 models (final model)** | **0.9859** | **89%** | **52.2%** |
| Betting market (reference) | 0.9754 | 100% | 53.6% |

- **Information matters more than the model.** Team performance (goal difference over the last 38 matches) holds almost all the signal. Ratings and recent form add little.
- **The top-5 ensemble is significantly better than the best single model** (−0.0041 log loss, 95% CI −0.0075 to −0.0009). The top-3 ensemble is not.
- **A deeper neural network** (two hidden layers) does well with team-performance features (0.9835), but it was not the best on validation, so we did not pick it.

<p align="center">
  <img src="figures/q1_logloss_grid.png" width="90%"><br>
  <em>Every model and feature set, with the top-5 ensemble and the market as reference lines.</em>
</p>

### Question 2: which matches are hardest?

| Strength gap (quintile) | Draw rate | Market vs baseline | Our model vs baseline |
|---|---|---|---|
| Q1 (closest teams) | 33% | +0.9% | −0.1% |
| Q2 | 26% | +0.6% | +0.2% |
| Q3 | 29% | +5.2% | +4.1% |
| Q4 | 21% | +17.1% | +15.8% |
| Q5 (widest gap) | 17% | +23.9% | +22.8% |

- **The strength gap is the one clear factor.** In a regression with eight pre-match traits at once, a larger strength gap makes a match significantly easier, for both the market and our model.
- **The closest 40% of matches are close to unpredictable,** even for the market.
- **Other traits matter little.** Season stage, promoted clubs and rest days have no clear effect. Matches where the away side is stronger are a bit easier for the market.
- **Most of a single match's difficulty is luck:** the traits explain only 7–9% of it.

<p align="center">
  <img src="figures/q2_hard_matches.png" width="90%"><br>
  <em>Left: how predictable each strength-gap quintile is. Right: regression of match difficulty on pre-match traits.</em>
</p>

### Question 3: where and why do we fall short of the bookmakers?

- **The market is better overall** (0.0104 log loss, 95% CI 0.0021 to 0.0192). The whole gap comes after round 10. In the first ten rounds our model and the market are level. A likely reason: during the season the market takes in injuries, line-ups and form that our data does not have.
- **Our model adds nothing the market lacks.** Combining both (stacking) is not better than the market alone. The model's weight is 0.31, with a 95% CI that includes zero.
- **When they disagree, the market is usually right.** For example, when our model rates the home team much higher than the market (48% vs 38%), the home team wins 39% of the time.
- **We cannot tell in advance where our model will win.** A gradient-boosting model (XGBoost, explained with SHAP) cannot predict the match-by-match gap (out-of-sample R² below 0.01).
- **Both share one blind spot: draws.** In the closest 20% of matches both under-predict draws by about 4–5 points. In the widest 20% both over-predict them by about 5–6 points.

<p align="center">
  <img src="figures/q3_vs_market.png" width="90%"><br>
  <em>Gap by strength-gap quintile, who is right when they disagree, what drives the gap (SHAP), and draw calibration.</em>
</p>

## Repository Structure

```
.
├── README.md
├── requirements.txt
├── run_all.sh               # Runs the full pipeline
├── src/                     # Pipeline code (one module per step)
├── figures/                 # All figures (PNG)
├── dashboard/               # Interactive dashboard (index.html + data.js)
├── report/
│   ├── report_en.md         # Earlier full report (older question order)
│   └── tables/              # Result tables (CSV)
├── docs/
│   └── technical_notes.md   # Pipeline outputs and data decisions
└── data/processed/          # Intermediate files (created by the pipeline, not tracked)
```

## Installation

Requires Python 3.10 or later.

```bash
git clone https://github.com/David926926/EPL_forecast.git
cd EPL_forecast
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

On macOS, LightGBM also needs OpenMP: `brew install libomp`.

## Data

The raw data is the [European Soccer Database](https://www.kaggle.com/datasets/hugomathien/soccer) on Kaggle (one SQLite file, about 300 MB). It is not in this repository.

1. Download the dataset from Kaggle and unzip it.
2. Put `database.sqlite` in the repository root.

We use only English Premier League matches (league ID 1729) from 2008/09 to 2015/16.

## Reproducing the Results

Run everything from the repository root:

```bash
bash run_all.sh
```

This takes about 20 minutes. You can also run the steps one by one, in this order:

| Step | Command | Output |
|---|---|---|
| 1. Extract matches | `python -m src.build_matches` | `data/processed/matches.parquet` |
| 2. Build features | `python -m src.features` | `data/processed/features.parquet` |
| 3. Market reference | `python -m src.market` | `data/processed/market.parquet` |
| Leakage checks | `python -m src.checks` | Stops if a check fails |
| 4. Match types | `python -m src.clustering` | `data/processed/segments.parquet`, `report/tables/cluster_*.csv` |
| 4. Figures | `python -m src.cluster_figures` | `figures/cluster_*.png` |
| 5. Per-group models | `python -m src.per_type_models` | `report/tables/models_*.csv`, `figures/models_*.png` (about 4 min) |
| 6. Training regimes | `python -m src.training_regimes` | `report/tables/regimes_*.csv`, `figures/regimes_*.png` (about 6 min) |
| 7. Robustness checks | `python -m src.robustness` | `report/tables/robustness_*.csv`, `figures/robustness_*.png` |
| **Question 1** | `python -m src.q1_global` | `report/tables/q1_*.csv`, `figures/q1_*.png` (about 4 min) |
| **Question 2** | `python -m src.q2_hard_matches` | `report/tables/q2_*.csv`, `figures/q2_hard_matches.png` |
| **Question 3** | `python -m src.q3_vs_market` | `report/tables/q3_*.csv`, `figures/q3_vs_market.png` |
| Dashboard data | `python -m src.export_dashboard` | `dashboard/data.js` |
| Result tables | `python -m src.make_output` | `report/all_results.md` (local only) |

All random seeds are fixed. Small differences can appear with different library versions.

## Dashboard

`dashboard/` holds an interactive dashboard for the showcase: a match centre (pick any test match and see our model's and the bookmakers' probabilities), then the results for each question.

- **Open it:** double-click `dashboard/index.html`. It works in any browser without a server. It needs an internet connection once to load the d3 charting library.
- **Update the numbers:** after rerunning the pipeline, run `python -m src.export_dashboard`. This rewrites `dashboard/data.js`.
- **Edit it:** change `dashboard/index.html` directly (text, layout, charts) and commit as usual. Each part of the page that shows data has a `data-draw="name"` attribute, and the script that fills it starts with `dash.draw('name', ...)`.
- **Put it online (optional):** a repository admin can turn on GitHub Pages for the `dashboard/` folder.

## Methodology

- **Features** (home minus away, built only from matches before kick-off):
  - F1: FIFA ratings of the starting XI by position;
  - F2: F1 + team performance (goal difference and shots on target per match over the last 38 matches, promoted-club flags);
  - F3: F2 + recent form and match context (last 5 matches, head-to-head, rest days, season stage, rotation);
  - T: team performance only, to test the layers in the other order.
- **Models**: logistic regression, decision tree, random forest, LightGBM, XGBoost, a one-layer neural network (MLP) and a deeper network (two hidden layers, 32 and 16 units).
- **Question 1**: every model is trained on all matches and tuned on the validation season. Ensembles average the top 3 or top 5 models by validation log loss, using only validation seasons before each test season. The top-5 ensemble was fixed in advance as the final model.
- **Question 2**: for each match, difficulty = the forecaster's log loss minus the frequency baseline's. A linear regression on eight pre-match traits, with bootstrap intervals, plus skill by strength-gap quintile.
- **Question 3**: log loss gap by match trait; stacking (a logarithmic opinion pool fitted on earlier test seasons only); disagreement bins; XGBoost with SHAP on the per-match gap (leave-one-season-out); calibration and draw bias by strength gap.
- **Evaluation**: four-fold rolling backtest (train on past seasons, tune on the next, test on the one after). 95% confidence intervals come from a paired bootstrap.

## Documentation

| Document | Contents |
|---|---|
| [`report/report_en.md`](report/report_en.md) | Earlier full report with the old research questions (grouping first). Many numbers still apply. |
| [`report/tables/`](report/tables/) | All result tables (CSV) |
| [`docs/technical_notes.md`](docs/technical_notes.md) | Pipeline outputs and data-processing details |

## Acknowledgments

Match data comes from the [European Soccer Database](https://www.kaggle.com/datasets/hugomathien/soccer) by Hugo Mathien on Kaggle. Use of the data follows the terms stated there.
