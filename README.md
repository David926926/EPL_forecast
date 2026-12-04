# Predicting Premier League Match Outcomes

We predict home win / draw / away win for English Premier League matches using only data available before kick-off. We then group matches by the strength gap the prediction step found most informative, ask whether the groups need their own models, and look at where our model falls short of the bookmakers.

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

1. **How well can pre-match data predict match outcomes, and which information matters?** We compare machine-learning models, neural networks and ensembles across four feature sets, all trained on every match.
2. **Do matches with different strength gaps behave differently, and do they need their own models?** We group matches with unsupervised learning on the key feature from Question 1, compare how predictable the groups are, and test group models against the global model.
3. **Where and why does our model fall short of the bookmakers?** We compare our final model with the betting market match by match.

Data: 3,040 matches from 2008/09 to 2015/16. We test on four seasons (2012/13–2015/16, 1,520 matches). Every choice (hyper-parameters, models, the key feature, blend weights) is made on validation seasons that end before the test season. Bookmaker odds are used only for comparison, never as a model input.

## Results

We score forecasts with **log loss** (lower is better). Guessing 1/3 for every outcome gives 1.099. *Gap closed* shows how far a forecast gets from the frequency baseline (0%) to the betting market (100%). Brackets are 95% paired-bootstrap intervals.

### Question 1: how well can we predict?

All 1,520 test matches:

| Method | Log loss | Gap closed | Accuracy |
|---|---|---|---|
| Frequency baseline (past outcome shares) | 1.0735 | 0% | 44.3% |
| Player ratings only (best model) | 1.0038 | 71% | 50.4% |
| Decision tree (best feature set) | 1.0042 | 71% | 52.2% |
| Logistic regression on the goal-difference gap only | 0.9874 | 88% | 52.6% |
| Best single model on validation (neural network, ratings + team performance, picked in every fold) | 0.9900 | 85% | 51.3% |
| Ensemble: average of the top 3 models on validation | 0.9885 | 87% | 51.6% |
| **Ensemble: average of the top 5 models on validation (final model)** | **0.9864** | **89%** | **52.0%** |
| Betting market (reference) | 0.9754 | 100% | 53.6% |

- **Information matters more than the model.** Team performance (goal difference over the last 38 matches) holds almost all the signal. Adding it to player ratings lowers log loss by about 0.015 for every model except the decision tree; adding ratings or recent form on top of it does not help.
- **The key feature is the goal-difference gap.** Among one-feature models scored on the validation seasons, the 38-match goal-difference gap is the best in every fold. Question 2 groups matches on it.
- **The top-5 ensemble is the final model.** It is better than the best single model (−0.0036 [−0.0069, −0.0005]) and than the top-3 ensemble (−0.0021 [−0.0039, −0.0001]). It is not better than the goal-difference logit alone (−0.0010 [−0.0090, +0.0064]).
- **Some models do better on test than the ones picked**, e.g. the one-layer network on team performance only (0.9818), but validation favoured the larger feature set, so we did not pick them.

<p align="center">
  <img src="figures/q1_logloss_grid.png" width="90%"><br>
  <em>Every model and feature set, with the models picked on validation and the market as reference lines.</em>
</p>

### Question 2: do strength-gap groups behave differently, and do they need their own models?

A three-component Gaussian mixture on |goal-difference gap| (fit on each fold's training seasons) splits matches at about 0.6 and 1.35 goals per match. Each match keeps its membership probabilities.

| Group | Test matches | Draw rate | Market vs group baseline | Our model vs group baseline | Gap closed by our model |
|---|---|---|---|---|---|
| Even | 744 | 29% | +1.3% [−0.1%, +2.7%] | +0.4% | 30% |
| Middle | 566 | 24% | +13.4% | +12.0% | 90% |
| Lopsided | 210 | 14% | +24.8% | +24.3% | 98% |

- **The groups differ a lot in predictability.** Even matches are close to unpredictable, even for the market. Lopsided matches are largely predictable, and there our model is nearly as good as the market.
- **But the data contain no natural clusters.** The gap has one skewed distribution: BIC needs three to five components only to fit its shape, and the groups are plain cut-points on one variable. The earlier grouping (on three gap variables) and simple tertiles lead to the same picture.
- **Group models do not help, and for the final model they hurt.** With the same five members trained per group and weighted by membership, log loss rises by +0.0097 [+0.0047, +0.0148]. A fixed 50/50 blend with the global model is still worse (+0.0035 [+0.0011, +0.0059]), and a blend weight tuned on validation jumps between 0 and 1 across folds. For logistic regression the differences are within noise. The groups are smaller, and within a group the strength gap varies less, so the flexible models overfit.
- **Most of a single match's difficulty is luck.** In a regression on eight pre-match traits, only a larger strength gap clearly makes a match easier, and the traits explain 7–9% of the variation.

<p align="center">
  <img src="figures/q2_groups_regimes.png" width="85%"><br>
  <em>The final model with group models, against the same model trained on all matches, overall and per group.</em>
</p>

### Question 3: where and why do we fall short of the bookmakers?

- **The market is better overall** (0.0110 [0.0027, 0.0198]). The whole gap comes after round 10. In the first ten rounds our model and the market are level (−0.0004). A likely reason: during the season the market takes in injuries, line-ups and form that our data does not have.
- **Our model adds nothing the market lacks.** Combining both (stacking) is not better than the market alone. The model's weight is 0.28, with a 95% CI that includes zero.
- **When they disagree, the market is usually right.** When our model rates the home team much higher than the market (48% vs 38%), the home team wins 38% of the time.
- **We cannot tell in advance where our model will win.** A gradient-boosting model (XGBoost, explained with SHAP) cannot predict the match-by-match gap (out-of-sample R² below 0.01).
- **Both share one blind spot: draws.** In the closest 20% of matches both under-predict draws by about 4.5 points. In the widest 20% both over-predict them by 5–6 points.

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
│   ├── report_en.md         # Full report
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
| **Question 1** | `python -m src.q1_global` | `report/tables/q1_*.csv` (incl. the key feature), `figures/q1_*.png` (about 5 min) |
| **Question 2**: groups | `python -m src.clustering` | `data/processed/segments.parquet`, `report/tables/cluster_*.csv` |
| Figures | `python -m src.cluster_figures` | `figures/cluster_*.png` |
| **Question 2**: group models | `python -m src.q2_groups` | `report/tables/q2_groups_*.csv`, `figures/q2_groups_*.png` (about 5 min) |
| **Question 2**: hard matches | `python -m src.q2_hard_matches` | `report/tables/q2_regression.csv`, `q2_skill_by_group.csv`, `figures/q2_hard_matches.png` |
| **Question 3** | `python -m src.q3_vs_market` | `report/tables/q3_*.csv`, `figures/q3_vs_market.png` |
| Robustness checks | `python -m src.robustness` | `report/tables/robustness_*.csv`, `figures/robustness_*.png` |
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
- **Question 1**: every model is trained on all matches and tuned on the validation season. The best single model and the top-3 / top-5 ensembles are picked by mean validation log loss over the validation seasons before each test season; the top-5 ensemble is the final model. The key feature is the one-feature logistic regression with the lowest validation log loss by the same rule.
- **Question 2**: a three-component Gaussian mixture on the absolute key feature, fit on each fold's training seasons, gives each match a membership in the even / middle / lopsided group. Group models are trained on each group's matches. Every test match is then predicted by the global model, by its own group's model, by the group models weighted by membership, and by blends of global and group models (a fixed 50/50 weight, or a weight chosen on validation). Predictability per group is skill against that group's own frequency baseline. A regression of per-match difficulty on eight pre-match traits adds which traits make a match hard.
- **Question 3**: log loss gap by match trait; stacking (a logarithmic opinion pool fitted on earlier test seasons only); disagreement bins; XGBoost with SHAP on the per-match gap (leave-one-season-out); calibration and draw bias by strength gap.
- **Evaluation**: four-fold rolling backtest (train on past seasons, tune on the next, test on the one after). 95% confidence intervals come from a paired bootstrap, cross-checked with a bootstrap over whole matchweeks.

## Documentation

| Document | Contents |
|---|---|
| [`report/report_en.md`](report/report_en.md) | Full report: evaluation method, pipeline, results and interpretation of every figure |
| [`report/tables/`](report/tables/) | All result tables (CSV) |
| [`docs/technical_notes.md`](docs/technical_notes.md) | Pipeline outputs and data-processing details |

## Acknowledgments

Match data comes from the [European Soccer Database](https://www.kaggle.com/datasets/hugomathien/soccer) by Hugo Mathien on Kaggle. Use of the data follows the terms stated there.
