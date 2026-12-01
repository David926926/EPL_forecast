# Predicting Premier League Match Outcomes

We predict home win / draw / away win for English Premier League matches using only data available before kick-off. Then we check whether close matches and one-sided matches differ in how predictable they are.

*Columbia University · Data Analysis and Machine Learning (DAML) · Group 8*

## Table of Contents

- [Research Questions](#research-questions)
- [Results](#results)
- [Repository Structure](#repository-structure)
- [Installation](#installation)
- [Data](#data)
- [Reproducing the Results](#reproducing-the-results)
- [Methodology](#methodology)
- [Documentation](#documentation)
- [Acknowledgments](#acknowledgments)

## Research Questions

We first predict, then group. The grouping step builds on what the prediction step finds.

1. **Which model and which features predict match outcomes best?** We train on all matches and compare six models and four feature sets.
2. **Does the strength gap between the two teams change how predictable a match is? Does training a separate model for each group help?** Question 1 shows that the strength gap is the main signal. So we group matches into *even*, *middle* and *lopsided* by strength gap, and compare per-group models with the global model from Question 1.

Data: 3,040 matches from 2008/09 to 2015/16. We test on four seasons (2012/13–2015/16, 1,520 matches). Bookmaker odds are used only as a reference point, never as a model input.

## Results

We score models with **log loss** (lower is better). Guessing 1/3 for every outcome gives 1.099. *Gap closed* shows how far a model gets from the frequency baseline (0%) to the betting market (100%).

### Question 1: which model and features work best

All 1,520 test matches:

| Method | Log loss | Gap closed | Accuracy |
|---|---|---|---|
| Frequency baseline (past outcome shares) | 1.0735 | 0% | 44.3% |
| Player ratings only (best model) | 1.0028 | 72% | 50.3% |
| Decision tree (best feature set) | 1.0042 | 71% | 52.2% |
| Logistic regression on goal-difference gap only | 0.9874 | 88% | 52.6% |
| **Best on validation: MLP, ratings + team performance** | **0.9900** | **85%** | **51.3%** |
| Logistic regression, team performance | 0.9839 | 91% | 52.9% |
| Best on test: MLP, team performance | 0.9818 | 93% | 53.0% |
| Betting market (reference) | 0.9754 | 100% | 53.6% |

- **Information matters more than the model.** Team performance (goal difference over the last 38 matches) holds almost all the signal. This one variable alone closes 88% of the gap.
- **Adding team performance to player ratings helps** (significant for 5 of 6 models). Adding ratings to team performance does not help. Recent form and match context do not help.
- **Models are close, except the decision tree.** On the validation seasons, the other five models are within 0.004 of each other. The model picked on validation (MLP) is only mid-ranked on the test seasons, so no model is clearly best.

### Question 2: does grouping by strength gap help

| Match type | Test matches | Draw rate | Market vs frequency baseline | Per-group model | Global model | Average of both |
|---|---|---|---|---|---|---|
| Even | 413 | 30.0% | 0.7% better | 1.0716 | 1.0828 | 1.0748 |
| Middle | 670 | 27.6% | 6.8% better | 1.0442 | 1.0248 | 1.0329 |
| Lopsided | 437 | 17.6% | 19.2% better | 0.8522 | 0.8489 | 0.8494 |
| All | 1,520 | 25.4% | 8.6% better | 0.9965 | 0.9900 | 0.9915 |

Log loss of the model picked in Question 1 (MLP, ratings + team performance), trained three ways.

- **Predictability depends a lot on the strength gap.** Even matches are close to random, even for the market. Lopsided matches are much easier.
- **Per-group models do not help.** Overall they are significantly worse than the global model (+0.0065). The middle group loses the most, because each group has fewer matches and a narrow range of strength gaps. Across all 25 model and feature combinations, the per-group model is never significantly better overall.
- **Averaging the two is about the same as the global model.** It is better in the even group and worse in the middle group.

<p align="center">
  <img src="figures/q2_outcomes_predictability.png" width="90%"><br>
  <em>Left: outcome shares by match type. Right: how much better than the frequency baseline each method is, by match type.</em>
</p>

## Repository Structure

```
.
├── README.md
├── requirements.txt
├── run_all.sh               # Runs the full pipeline
├── src/                     # Pipeline code (one module per step)
├── figures/                 # All figures (PNG)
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
| **Question 1** | `python -m src.q1_global` | `report/tables/q1_*.csv`, `figures/q1_*.png` (about 2 min) |
| **Question 2** | `python -m src.q2_grouping` | `report/tables/q2_*.csv`, `figures/q2_*.png` |
| Result tables | `python -m src.make_output` | `report/all_results.md` (local only) |

All random seeds are fixed. Small differences can appear with different library versions.

## Methodology

- **Features** (home minus away, built only from matches before kick-off):
  - F1: FIFA ratings of the starting XI by position;
  - F2: F1 + team performance (goal difference and shots on target per match over the last 38 matches, promoted-club flags);
  - F3: F2 + recent form and match context (last 5 matches, head-to-head, rest days, season stage, rotation);
  - T: team performance only, to test the layers in the other order.
- **Models**: logistic regression, decision tree, random forest, LightGBM, XGBoost and MLP.
- **Question 1**: every model is trained on all matches and tuned on the validation season. The best model is chosen by validation log loss, not by test results.
- **Question 2**: a Gaussian mixture model groups matches by three strength-gap measures (absolute goal-difference gap, rating gap and form gap). We compare per-group training, global training (Question 1) and a 50/50 average of the two, on the same test matches.
- **Evaluation**: four-fold rolling backtest (train on past seasons, tune on the next, test on the one after). 95% confidence intervals come from a paired bootstrap.

## Documentation

| Document | Contents |
|---|---|
| [`report/report_en.md`](report/report_en.md) | Earlier full report. It uses the old question order (grouping first), but most numbers still apply. |
| [`report/tables/`](report/tables/) | All result tables (CSV) |
| [`docs/technical_notes.md`](docs/technical_notes.md) | Pipeline outputs and data-processing details |

## Acknowledgments

Match data comes from the [European Soccer Database](https://www.kaggle.com/datasets/hugomathien/soccer) by Hugo Mathien on Kaggle. Use of the data follows the terms stated there.
