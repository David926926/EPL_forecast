#!/usr/bin/env bash
# Rebuild everything from database.sqlite (about 20 minutes, mostly the model fitting).
set -euo pipefail
cd "$(dirname "$0")"
python -m src.build_matches      # data  -> matches.parquet
python -m src.features           # data  -> features.parquet
python -m src.market             # data  -> market.parquet, baseline_scores.csv (odds: benchmark only)
python -m src.checks             # leakage / recomputation checkpoints (asserts)
python -m src.q1_global          # Q1    -> q1_predictions.parquet, q1_key_feature.csv, report/tables/q1_*.csv, figures/q1_*.png (~5 min)
python -m src.clustering         # Q2    -> segments.parquet (groups on Q1's key feature), report/tables/cluster_*.csv
python -m src.cluster_figures    # Q2    -> figures/cluster_*.png
python -m src.q2_groups          # Q2    -> q2_predictions.parquet, report/tables/q2_groups_*.csv, figures/q2_groups_*.png (~5 min)
python -m src.q2_hard_matches    # Q2    -> report/tables/q2_regression.csv, q2_skill_by_group.csv, figures/q2_hard_matches.png
python -m src.q3_vs_market       # Q3    -> report/tables/q3_*.csv, figures/q3_vs_market.png
python -m src.robustness         # checks -> report/tables/robustness_*.csv, figures/robustness_*.png
python -m src.export_dashboard   # dashboard/data.js for dashboard/index.html
python -m src.make_output        # report/all_results.md (every result table in one file, local only)
