# Goal-difference pipeline

This folder is a separate run. It does not change the original models, features, or training code in `src/`.

What it does:

1. Supervised: on all matches, compare pre-match features and keep a logistic regression on the 38-match goal-difference gap.
2. Unsupervised: a 3-component Gaussian mixture on the absolute goal-difference gap only. Match results are not used. Each match keeps a soft membership.
3. Ensemble: mix the global model with the three group models. The mix weight is chosen on the validation season.

The published top-5 ensemble is only used as a comparison. Its predictions are read from `dashboard/data.js` and are not refit.

```bash
python gd38_pipeline/run.py
```

`dashboard/data.js` only contains the 1,520 matches from 2012/13–2015/16. Earlier seasons were not uploaded, so this run trains on 2012/13–2013/14 and tests on 2014/15–2015/16. Outputs are written in this folder.
