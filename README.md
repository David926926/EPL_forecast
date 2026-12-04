# Predicting Premier League Match Outcomes

We predict home win, draw or away win for Premier League matches using only information available before kickoff. We then group matches by strength gap, check whether the groups need their own models, and compare our model with the bookmakers.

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

1. **How well can we predict a match before kickoff, and which information matters?** Seven models and two ensembles on four feature sets.
2. **Do close and lopsided matches behave differently, and do they need their own models?** We cluster matches on the most useful feature from Question 1 and compare group models with one global model.
3. **Where does our model fall short of the bookmakers, and why?** A match by match comparison with the betting market.

Data: 3,040 matches from 2008/09 to 2015/16. The test set is the last four seasons (1,520 matches). Hyperparameters, models, the key feature and blend weights are all chosen on validation seasons that end before the test season. Bookmaker odds are a benchmark only, never a model input.

## Results

Forecasts are scored by log loss (lower is better). Giving 1/3 to every outcome scores 1.099. "Gap closed" places a forecast between the frequency baseline (0%) and the betting market (100%). Brackets are 95% bootstrap intervals.

### Question 1: how well can we predict?

All 1,520 test matches:

| Method | Log loss | Gap closed | Accuracy |
|---|---|---|---|
| Frequency baseline (past outcome shares) | 1.0735 | 0% | 44.3% |
| Player ratings only, best model | 1.0038 | 71% | 50.4% |
| Decision tree, best feature set | 1.0042 | 71% | 52.2% |
| Logistic regression on the goal difference gap alone | 0.9874 | 88% | 52.6% |
| Best single model on validation (MLP on ratings and team stats) | 0.9900 | 85% | 51.3% |
| Average of the top 3 models on validation | 0.9885 | 87% | 51.6% |
| **Average of the top 5 models on validation (final model)** | **0.9864** | **89%** | **52.0%** |
| Betting market | 0.9754 | 100% | 53.6% |

- Team performance carries most of the signal. Adding goal difference over the last 38 matches to player ratings lowers log loss by about 0.015 for every model except the decision tree. Ratings or recent form on top of it add nothing.
- The goal difference gap is the most useful single feature in every fold, so Question 2 groups matches on it.
- The top 5 average beats the best single model (−0.0036 [−0.0069, −0.0005]) and the top 3 average (−0.0021 [−0.0039, −0.0001]), but not the goal difference logistic regression alone (−0.0010 [−0.0090, +0.0064]).
- Some models score better on test, such as the MLP on team stats only (0.9818). Validation did not favour them, so we did not pick them.

<p align="center">
  <img src="figures/q1_logloss_grid.png" width="90%"><br>
  <em>Every model and feature set, with the models picked on validation and the market as reference lines.</em>
</p>

### Question 2: do close and lopsided matches need their own models?

We fit a Gaussian mixture with three components to the absolute goal difference gap, on each fold's training seasons. It splits matches at about 0.6 and 1.36 goals per match, and each match keeps its probability of belonging to each group.

| Group | Test matches | Draw rate | Market vs group baseline | Our model vs group baseline | Gap closed |
|---|---|---|---|---|---|
| Even | 744 | 29% | +1.3% [−0.1%, +2.7%] | +0.4% | 30% |
| Middle | 566 | 24% | +13.4% | +12.0% | 90% |
| Lopsided | 210 | 14% | +24.8% | +24.3% | 98% |

- Even matches are almost unpredictable, even for the market. In lopsided matches our model is nearly as good as the market.
- The groups are not natural clusters. The gap has a single skewed distribution, and the groups are just two cut points on it. Tertiles and the earlier grouping on three gap variables give the same picture.
- Group models do not help. For the final model, weighting group models by membership raises log loss by 0.0097 [0.0047, 0.0148], and an even mix with the global model still raises it by 0.0035 [0.0011, 0.0059]. A mixing weight tuned on validation swings between 0 and 1 across folds. For logistic regression the differences are within noise. Each group has fewer matches and a narrower range of gaps, so the flexible models overfit.
- How hard a single match is to predict is mostly luck. Eight match traits explain only 7 to 9% of it, and only a larger strength gap clearly makes a match easier.

<p align="center">
  <img src="figures/q2_groups_regimes.png" width="85%"><br>
  <em>Final model: group models against one global model, overall and by group.</em>
</p>

### Question 3: where and why do we fall short of the bookmakers?

- The market is better overall by 0.0110 [0.0027, 0.0198], and the whole gap opens after round 10. Over the first ten rounds the two are level (−0.0004). The market likely picks up injuries, lineups and form during the season that our data misses.
- Our model adds nothing to the market. Stacking the two is no better than the market alone, and the model's weight (0.28) has an interval that includes zero.
- When they disagree, the market is usually right. Where our model gives the home side 48% and the market 38%, the home side wins 38% of the time.
- We cannot tell in advance where our model will do better. XGBoost with SHAP explains less than 1% of the match by match gap out of sample.
- Both miss on draws. In the closest 20% of matches both predict about 4.5 points too few draws, and in the widest 20% about 5 to 6 points too many.

<p align="center">
  <img src="figures/q3_vs_market.png" width="90%"><br>
  <em>Gap by strength gap quintile, who is right when they disagree, SHAP drivers and draw calibration.</em>
</p>

## Repository Structure

```
.
├── README.md
├── requirements.txt
├── run_all.sh               # Runs the full pipeline
├── src/                     # Pipeline code, one module per step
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

We use only Premier League matches (league ID 1729) from 2008/09 to 2015/16.

## Reproducing the Results

Run everything from the repository root:

```bash
bash run_all.sh
```

This takes about 20 minutes. To run the steps one by one, use this order:

| Step | Command | Output |
|---|---|---|
| 1. Extract matches | `python -m src.build_matches` | `data/processed/matches.parquet` |
| 2. Build features | `python -m src.features` | `data/processed/features.parquet` |
| 3. Market benchmark | `python -m src.market` | `data/processed/market.parquet` |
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

All random seeds are fixed. Results can differ slightly across library versions.

## Dashboard

`dashboard/` holds an interactive dashboard for the showcase. It opens with a match centre, where you pick any test match and see our model's and the bookmakers' probabilities, followed by the results for each question.

- **Open it:** double click `dashboard/index.html`. It works in any browser without a server, but needs an internet connection once to load d3.
- **Update the numbers:** after rerunning the pipeline, run `python -m src.export_dashboard`. This rewrites `dashboard/data.js`.
- **Edit it:** change `dashboard/index.html` directly and commit as usual. Each part of the page that shows data has a `data-draw="name"` attribute, and the code that fills it starts with `dash.draw('name', ...)`.
- **Put it online (optional):** a repository admin can turn on GitHub Pages for the `dashboard/` folder.

## Methodology

- **Features** (home minus away, built only from matches before kickoff):
  - F1: FIFA ratings of the starting XI by position
  - F2: F1 plus team stats (goal difference and shots on target per match over the last 38 matches, promoted club flags)
  - F3: F2 plus recent form and context (last 5 matches, previous meetings, rest days, season stage, rotation)
  - T: team stats only, to test the layers in reverse order
- **Models**: logistic regression, decision tree, random forest, LightGBM, XGBoost, an MLP with one hidden layer and a deeper MLP (two hidden layers of 32 and 16 units).
- **Question 1**: every model is trained on all matches and tuned on the validation season. The best single model and the top 3 and top 5 averages are picked by mean validation log loss over all validation seasons before the test season. The key feature is picked the same way, from logistic regressions on one feature each.
- **Question 2**: a Gaussian mixture with three components on the absolute key feature, fit on training seasons, gives each match a membership in the even, middle and lopsided groups. We predict each test match with the global model, its own group's model, the group models weighted by membership, and a mix of global and group models (fixed at 50/50 or tuned on validation). Predictability in each group is measured against that group's own frequency baseline. A regression on eight match traits shows which traits make a match hard.
- **Question 3**: log loss gap by match trait; stacking (a logarithmic opinion pool fit on earlier test seasons only); disagreement bins; XGBoost with SHAP on the gap for each match, leaving out one season at a time; calibration and draw bias by strength gap.
- **Evaluation**: rolling backtest over four folds (train on past seasons, tune on the next, test on the one after). Confidence intervals come from a paired bootstrap, checked against a bootstrap over whole matchweeks.

## Documentation

| Document | Contents |
|---|---|
| [`report/report_en.md`](report/report_en.md) | Full report: evaluation, pipeline, results and every figure explained |
| [`report/tables/`](report/tables/) | All result tables (CSV) |
| [`docs/technical_notes.md`](docs/technical_notes.md) | Pipeline outputs and data processing details |

## Acknowledgments

Match data comes from the [European Soccer Database](https://www.kaggle.com/datasets/hugomathien/soccer) by Hugo Mathien on Kaggle, used under the terms stated there.
