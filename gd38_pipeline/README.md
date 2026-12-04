# Goal-difference pipeline

This folder is a separate run. It does not change the original models, features, or training code in `src/`.

What it does:

1. Supervised: on all matches, compare pre-match features and keep a logistic regression on the 38-match goal-difference gap.
2. Unsupervised: a 3-component Gaussian mixture on the absolute goal-difference gap only. Match results are not used. Each match keeps a soft membership.
3. Ensemble: mix the global model with the three group models. The mix weight is chosen on the validation season.

The match data is in `gd38_pipeline/seasons/`: eight files, 3,040 Premier League matches from 2008/09 to 2015/16 (football-data.co.uk). 2008/09 is only used to build the pre-match history. Training starts in 2009/10. The test set is 2012/13–2015/16, 1,520 matches, the same split as the original project. These files do not include player ratings.

The published top-5 ensemble is only used as a comparison. Its predictions are read from `dashboard/data.js` and are not refit.

```bash
python gd38_pipeline/run.py
```

Outputs are written in this folder.
