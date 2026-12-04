# Predicting EPL Match Outcomes: Prediction, Strength-Gap Groups and the Market

> Group 8 · Data: English Premier League 2008/09–2015/16 (3,040 matches)
> All result tables are in [`tables/`](tables/) (CSV).

---

## The Storyline

We start from one question: **how much of a football match can be predicted before kickoff from public data, and how close can we get to the bookmakers?** Each answer leads to the next question.

**Step 1. Predict (Question 1).** We train seven models on four feature sets using every match, and pick models only on validation seasons. The best forecast, an average of five models, closes 89% of the gap between a naive frequency forecast and the betting market. The comparison also shows which information matters: almost all of the signal is in one variable, the gap in goal difference per match over the last 38 matches. We call it the key feature.

**Step 2. Group (Question 2).** If one variable, the strength gap, drives the forecast, then close matches and lopsided matches may be different problems. We group matches on the key feature with an unsupervised Gaussian mixture and ask two things. Are some groups much harder to predict? Yes: evenly matched games are almost unpredictable even for the market, while lopsided games are largely predictable. Do the groups need their own models? No: the groups are cut points on one continuous variable rather than natural clusters, and group models make the final model worse.

**Step 3. Compare with the market (Question 3).** Even the best model trails the market. We ask where the shortfall is and whether our model knows anything the market does not. The whole shortfall appears after round 10, consistent with injury, lineup and form news that the market uses and our data lacks. Our model adds nothing to the market, and both share one blind spot when pricing draws.

| | Question | Method | Answer |
|---|---|---|---|
| Q1 | How well can we predict, and what matters? | 7 models × 4 feature sets, ensembles, rolling backtest | 89% of the gap closed; the goal difference gap carries the signal |
| Q2 | Do close and lopsided matches differ, and do they need their own models? | Gaussian mixture on the key feature; group models vs one global model | Predictability rises steeply with the gap; group models do not help |
| Q3 | Where and why do we trail the market? | Gap by match trait, stacking, disagreement, SHAP, calibration | The shortfall comes after round 10; our model adds nothing to the market |

**Why this order.** An earlier version clustered first, on three gap variables chosen by hand, and then modelled each group. The grouping rested on an assumption, and the weakest result (no natural clusters) came first. Predicting first lets the data choose the grouping variable. Every choice, the key feature included, is made on validation seasons before the test season, so the grouping never uses test results.

---

## 1. Background and Research Questions

Football matches differ in how predictable they are. When a strong team meets a weak one, the outcome is usually fairly certain; when two closely matched teams meet, a home win, a draw and an away win are all plausible. This project first builds the best forecast it can from pre-match data, then uses what that forecast learned to group matches and study how predictability varies, and finally compares the forecast with the betting market.

**Data**: the English Premier League subset of the Kaggle European Soccer Database, eight seasons from 2008/09 to 2015/16 (3,040 matches). It contains:
- final scores;
- starting line-ups and player positions;
- FIFA player ratings;
- match event records (shots, shots on target, etc.);
- odds from six bookmakers.

**Prediction task**: before each match kicks off, output the probabilities of a home win, a draw and an away win (denoted H, D and A below), which sum to one.

**Research questions**:
1. **How well can pre-match data predict match outcomes, and which information matters?** All models are trained on every match.
2. **Do matches with different strength gaps behave differently, and do they need their own models?** Matches are grouped by unsupervised learning on the key feature found in Question 1.
3. **Where and why does our model fall short of the bookmakers?**

---

## 2. Evaluation Methodology

### Evaluation metric: log loss

A model outputs probabilities for three outcomes, but only one outcome occurs. Evaluation therefore centers on **how much probability the model assigned to the outcome that actually happened**. The more probability it assigned, the better the forecast.

Log loss takes the negative logarithm of the probability assigned to the actual outcome in each match and averages over all matches:

$$
\text{LogLoss} = -\frac{1}{N}\sum_{i=1}^{N} \ln \hat p_{i,\,y_i}
$$

where $y_i$ is the actual outcome of match $i$ and $\hat p_{i,\,y_i}$ is the probability the model assigned to it. Lower is better.

**Worked example**: four 2015/16 matches and the forecasts of our final model.

| Match | Score | Actual | Forecast H / D / A | Prob. of actual outcome | Loss for this match |
|---|---|---|---|---|---|
| Arsenal vs Manchester United | 3-0 | H | **0.541** / 0.266 / 0.193 | 0.541 | −ln 0.541 = 0.614 |
| Watford vs Southampton | 0-0 | D | 0.343 / **0.331** / 0.326 | 0.331 | −ln 0.331 = 1.106 |
| Bournemouth vs Aston Villa | 0-1 | A | 0.431 / 0.305 / **0.264** | 0.264 | −ln 0.264 = 1.332 |
| Bournemouth vs Sunderland | 2-0 | H | **0.411** / 0.308 / 0.280 | 0.411 | −ln 0.411 = 0.888 |

The log loss over these four matches is (0.614 + 1.106 + 1.332 + 0.888) / 4 = **0.985**. Every log loss in this report is computed in the same way, match by match over the test matches, and then averaged.

**Properties of the metric**:
- **Logarithmic penalty**: the loss grows quickly as the probability of the actual outcome falls. A probability of 50% costs 0.69, 20% costs 1.61 and 1% costs 4.61, so confident mistakes are punished heavily.
- **The other two probabilities matter indirectly**: because the three probabilities sum to one, any probability placed on wrong outcomes is taken away from the actual one.
- **It is a strictly proper scoring rule**: log loss equals the average negative log-likelihood per match (the multiclass cross-entropy). Its expected value is minimized only when the model reports the true probabilities, so it measures the accuracy of the probabilities themselves.
- **It matches the training objective**: logistic regression, XGBoost, LightGBM and the neural networks all minimize this same quantity during training.
- **An intuitive conversion**: $e^{-\text{LogLoss}}$ is the geometric-mean probability the model assigns to the actual outcome.

**Reference values**: guessing 1/3 for every outcome gives ln 3 ≈ 1.099; a perfect forecast gives 0.

**Secondary metrics**: we also computed the Brier score (squared error between the probabilities and the 0/1 outcome), the ranked probability score, RPS (which respects the ordering H > D > A), and accuracy. They lead to the same conclusions as log loss.

### Baselines

Three baselines put each log loss in context.

**Frequency baseline**: ignore all team information and forecast every match with the historical outcome shares from the training period.
- For example, to forecast 2015/16, the home-win, draw and away-win shares over 2009/10–2014/15 were 46.5%, 25.4% and 28.1%, so every 2015/16 match receives the forecast (0.465, 0.254, 0.281).
- When analyzing one group of matches, only that group's historical shares are used, e.g. (0.458, 0.275, 0.267) for even matches and (0.509, 0.164, 0.326) for lopsided ones in 2015/16.
- The frequency baseline represents knowing only the basic regularities (home advantage, roughly a quarter of matches drawn). It is the **floor** that a model should beat.

**Single-variable strength baseline**: a multinomial logistic regression on one variable, the difference between the two teams' average goal difference per match over their last 38 matches (about one season), denoted `gd38_diff`. It tests whether additional features and more complex models add any value.

**Market baseline**: probabilities derived from bookmaker odds.
- **Conversion**: the reciprocals of the odds sum to slightly more than one; the excess is the bookmaker's margin. Dividing each reciprocal by their sum removes the margin. For example, odds of 2.00 / 3.40 / 4.00 give reciprocals of 0.500 / 0.294 / 0.250, which sum to 1.044; after normalization the probabilities are 0.479 / 0.282 / 0.239.
- **Market consensus**: the average of the normalized probabilities from six bookmakers (B365, BW, IW, LB, WH, VC).
- **Role**: odds incorporate almost all public information (strength, form, injuries, line-ups), so the market serves as the **upper reference** for forecasting performance.
- **Not a feature**: odds are used only as a baseline and never enter any model or the grouping. If odds were used as features, the models would mostly rely on them, and the value of the other pre-match data could not be assessed. (Question 3 combines model and market probabilities once, as a diagnostic of what the model knows; that combination is not a forecasting model.)

### Relative metrics

Groups of matches differ in intrinsic difficulty, so absolute log loss values cannot be compared across groups. We therefore use two metrics defined relative to the baselines.

**Share of the gap closed**: treat the difference between the frequency baseline and the market as a distance, and measure how much of it a model covers.

$$
\text{Share of gap closed} = \frac{\text{frequency baseline} - \text{model}}{\text{frequency baseline} - \text{market}}
$$

For the middle group, the frequency baseline is 1.0800 and the market 0.9358, a gap of 0.1442. The single-variable strength baseline scores 0.9497, which is 0.1303 below the frequency baseline, so it closes 0.1303 / 0.1442 ≈ 90% of the gap. 0% means no better than the frequency baseline; 100% means matching the market.

**Skill score**: the percentage by which a forecast's log loss is lower than the frequency baseline of its group.

$$
\text{Skill} = 1 - \frac{\text{model}}{\text{frequency baseline}}
$$

For the lopsided group, the frequency baseline is 0.999 and the market 0.751, so the market's skill is 1 − 0.751 / 0.999 ≈ 25%.

### Significance testing

Differences in log loss between models are typically around 0.01, so we need to know whether they exceed sampling noise. We use a **paired bootstrap**:
1. compute the per-match difference in loss between the two forecasts;
2. resample the matches with replacement 2,000 times and compute the mean difference each time;
3. take the 2.5% and 97.5% quantiles as the 95% confidence interval.

A difference is called significant if the interval excludes zero. All bracketed numbers in this report are 95% intervals obtained this way. Section 7 repeats the key contrasts with a bootstrap over whole matchweeks.

---

## 3. Modeling Pipeline

```
database.sqlite (3,040 EPL matches)
   │
   ├─ Data        extract matches, line-ups, odds and event records
   ├─ Features    pre-match features (information available before kick-off only)
   ├─ Market      odds → market probabilities (baseline only)
   ├─ Question 1  supervised: 7 models × 4 feature sets on all matches; models and the key feature picked on validation
   ├─ Question 2  unsupervised: group matches on the key feature; then group models vs the global model
   ├─ Question 3  the final model vs the market
   └─ Robustness  per-season results, matchweek bootstrap, calibration
```

### Data split: rolling backtest

Football data change over time, so the split is strictly chronological: models are trained on past seasons and evaluated on later ones. We use a four-fold expanding-window backtest:

| Fold | Train | Validation (tuning and selection) | Test |
|---|---|---|---|
| 1 | 2009/10–2010/11 | 2011/12 | 2012/13 |
| 2 | 2009/10–2011/12 | 2012/13 | 2013/14 |
| 3 | 2009/10–2012/13 | 2013/14 | 2014/15 |
| 4 | 2009/10–2013/14 | 2014/15 | 2015/16 |

- **2008/09 is not used for modeling**: rolling statistics such as the 38-match window need one season of history, so this season is used only to compute features.
- **Fitting scope**: standardization, the grouping and tuning are fit only on each fold's training and validation seasons.
- **Selection without look-ahead**: the validation season of fold k+1 is the test season of fold k. Whenever we pick a model, an ensemble or the key feature for fold k, we therefore use only the validation seasons of folds 1…k, which all end before fold k's test season.
- **Pooled results**: results are pooled over the four test seasons, 1,520 matches in total. Using several test seasons protects against one unusual season (2015/16 was Leicester City's title season).

### Feature construction

Pre-match features are organized into three nested layers, from individual player ability, to overall team performance, to the circumstances of the specific match. All variables are home minus away.

| Layer | Variables | Count | Meaning |
|---|---|---|---|
| **F1 player ratings** | FIFA rating differences of the starting XI for goalkeeper, defenders, midfielders and forwards | 4 | Individual player ability |
| **F2 = F1 + team performance** | `gd38_diff` (average goal difference per match over the last 38 matches), `sot38_diff` (average shots on target over the last 38 matches), promoted-club flags for both teams | 8 | Team factors beyond the ratings, such as tactics, coaching, cohesion and squad depth |
| **F3 = F2 + recent form and context** | 5-match differences in points, goal difference and shots on target; `goal_env` (both teams' recent goals for plus against); head-to-head record with a missing flag; rest-day difference; season stage; rating difference between today's XI and the XI of the last 10 matches | 17 | Recent form, rotation and fixture schedule |

**Reverse-order reference T**: in a nested design, the increment from adding a layer depends on the order of addition. We therefore also fit T, which contains only the four team-performance variables added in F2. This allows comparisons in both directions:
- **F2 vs F1**: the gain from adding team performance on top of ratings;
- **F2 vs T**: the gain from adding ratings on top of team performance.

**Preventing leakage**:
- all rolling statistics use only matches completed before kick-off;
- each player's rating is the latest one dated strictly before the match;
- an independent implementation recomputed the features for 400 random matches and matched exactly.

**Data processing**:
- **Promoted clubs**: slots in the 38-match window from outside the Premier League are filled with the average of previously promoted clubs, about −0.5 goals per match.
- **Shots on target**: the raw event records exclude goals from shots on target, so goals were added back.

### Models

| Item | Setting |
|---|---|
| Models | Seven: multinomial logistic regression (L2 regularization); a single decision tree, CART (depth 2–6, leaf probabilities Laplace-smoothed to avoid zero probabilities); random forest (300 trees, sigmoid calibration); LightGBM and XGBoost (learning rate 0.02, early stopping on the validation set); a one-layer neural network, MLP (16 hidden units); a deeper network (two hidden layers, 32 and 16 units). Both networks average 5 random seeds |
| Ensemble learning | Random forest (bagging), LightGBM and XGBoost (boosting) are ensembles of decision trees; CART is their common base learner and measures the gain from ensembling |
| Feature sets | F1, F1+F2, F1+F2+F3, T, plus the one-variable `gd38_diff` logit |
| Tuning and prediction | Hyperparameters are selected by log loss on the validation season; the model is refit on training plus validation data and predicts the test season once |

---

## 4. Question 1: How Well Can Pre-Match Data Predict the Result?

All models in this section are trained on every match of the training seasons and scored on all 1,520 test matches.

![Every model and feature set](../figures/q1_logloss_grid.png)

**What the figure shows**:
- **x-axis**: the nested feature sets F1 → F1+F2 → F1+F2+F3 (connected by lines) and the reverse-order reference T (diamonds, right).
- **Seven colors**: the seven models.
- **Horizontal lines**: dotted is the frequency baseline, dashed the single-variable strength baseline, dash-dotted the best single model picked on validation, solid blue the top-5 ensemble (final model), solid grey the market.
- Lower is better.

| Method | Log loss | Gap closed | Accuracy |
|---|---|---|---|
| Frequency baseline (past outcome shares) | 1.0735 | 0% | 44.3% |
| Player ratings only (best model, random forest F1) | 1.0038 | 71% | 50.4% |
| Decision tree (best feature set, T) | 1.0042 | 71% | 52.2% |
| Logistic regression on `gd38_diff` only | 0.9874 | 88% | 52.6% |
| Best single model on validation (MLP F2 in every fold) | 0.9900 | 85% | 51.3% |
| Ensemble: average of the top 3 models on validation | 0.9885 | 87% | 51.6% |
| **Ensemble: average of the top 5 models on validation (final model)** | **0.9864** | **89%** | **52.0%** |
| Betting market (reference) | 0.9754 | 100% | 53.6% |

### Feature layers

![Layer increments](../figures/q1_layer_increments.png)

**What the figure shows**: for each model, the change in log loss from adding a feature layer, with 95% intervals; filled points are significant. Left: team performance added to ratings (F2 − F1). Middle: recent form and context added (F3 − F2). Right: ratings added to team performance (F2 − T).

**Findings**:
- **Team performance carries the signal.** Adding it to player ratings lowers log loss by 0.014–0.016 for six of the seven models, all significant (logistic regression −0.0152 [−0.0208, −0.0092]); only the single decision tree does not benefit.
- **Ratings add nothing on top of team performance.** F2 − T is positive for every model, significantly so for logistic regression (+0.0079 [+0.0005, +0.0148]) and the MLP (+0.0082 [+0.0004, +0.0156]). The information in the ratings is largely contained in goal difference, but not the reverse. A likely reason is that FIFA ratings are updated rarely and describe individuals, while the 38-match goal difference comes from results and reflects coaching, tactics and squad depth.
- **Recent form and context (F3) add no reliable value**: no model improves significantly.
- **Player ratings alone predict much worse than goal difference alone** (logistic regression F1 − `gd38_diff` logit: +0.0194 [+0.0080, +0.0301]).

### Models

Comparing each model on its best feature set (T in every case):

| Model | Family | Log loss | Gap closed |
|---|---|---|---|
| CART | Single tree | 1.0042 | 71% |
| LightGBM | Boosting | 0.9891 | 86% |
| XGBoost | Boosting | 0.9862 | 89% |
| Random forest | Bagging | 0.9842 | 91% |
| Logistic regression | Linear | 0.9839 | 91% |
| Deeper network | Neural network | 0.9835 | 92% |
| MLP | Neural network | 0.9818 | 93% |
| Strength baseline (reference) | Linear, one variable | 0.9874 | 88% |

**Findings**:
- **Ensembles of trees clearly beat a single tree**: from CART to random forest, log loss falls from 1.0042 to 0.9842. A single tree's predictions vary strongly with the training data, and averaging many trees reduces this variance. Bagging (random forest) does better than boosting on this small, noisy data.
- **Flexible models gain little over logistic regression.** The best cell on test, the MLP on T (0.9818), beats the strength baseline by 0.0056 [0.0007, 0.0105], while logistic regression on T does not (−0.0036 [−0.0080, +0.0008]). Outcomes depend on the strength gap through a smooth, nearly monotone relationship that a linear model already captures.

### Picking models on validation

The best cells on test (MLP or logistic regression on T) are not what validation picks: on the validation seasons the larger F2 feature set looks slightly better. We report the models that a forecaster could have chosen in advance:
- **Best single model**: the cell with the lowest mean validation log loss over the validation seasons before each test season. It is the MLP on F2 in every fold (0.9900).
- **Top-3 and top-5 ensembles**: the equal-weight average of the 3 or 5 best cells by the same rule. The members change slightly between folds (e.g. fold 1: MLP F2, XGBoost F2, LightGBM F2, logistic regression F2 and F3); see `q1_ensemble_members.csv`.

**Findings**:
- **The top-5 ensemble is better than the best single model** (−0.0036 [−0.0069, −0.0005]) **and than the top-3 ensemble** (−0.0021 [−0.0039, −0.0001]). The top-3 ensemble is not significantly better than the best single model (−0.0015 [−0.0056, +0.0022]). Averaging adds robustness: it protects against picking one model that happens to be over-tuned to validation.
- **The top-5 ensemble is the final model** used in Questions 2 and 3. It is level with the one-variable strength baseline (−0.0010 [−0.0090, +0.0064]) and trails the market by 0.0110 [0.0027, 0.0198].

### The key feature for Question 2

For every continuous pre-match feature, a one-feature logistic regression is fit on the training seasons and scored on the validation season; for fold k the feature with the lowest mean validation log loss over folds 1…k is the key feature. **It is `gd38_diff` in every fold**, followed by the midfield rating difference and the 38-match shots-on-target difference (`q1_key_feature.csv`). In fold 3 alone, shots on target was best on its own validation season (0.943 vs 0.949), but over folds 1–3 goal difference remains first.

**Answer to Question 1**: public pre-match data close 89% of the gap between the frequency baseline and the market. Almost all of the signal is in one variable, the 38-match goal-difference gap; more features and more flexible models add little, and an ensemble picked on validation is the most reliable way to use them.

---

## 5. Question 2: Strength-Gap Groups

### 5.1 Grouping matches on the key feature

Before grouping, we check how the size of the strength gap relates to outcomes.

![Draw rate vs strength gap](../figures/cluster_draw_vs_strength_gap.png)

**What the figure shows**: all matches split into ten groups by |`gd38_diff`|, from smallest to largest (tick labels are group medians). Blue: actual draw rate with 95% intervals. Orange: average market draw probability. Grey dashed: overall draw rate, 25.8%.

**Findings**: the draw rate is about 35% in the closest decile and about 15% in the widest, falling steadily as the gap grows. The market's draw probability also falls, but more gently; in the closest decile it implies about 28%.

**Procedure** (each fold separately, fit on its training seasons only):
1. **Grouping variable**: the absolute value of the key feature, |`gd38_diff`|, the size of the gap regardless of which team is stronger. Standardized with training mean and standard deviation.
2. **Gaussian mixture model** with three components, ordered by their mean: **even** < **middle** < **lopsided**. Three groups are fixed in advance, matching the question; BIC and silhouette for k = 1…6 are reported below as evidence on cluster structure.
3. **Membership**: each match keeps the mixture's posterior probabilities (p_even, p_middle, p_lopsided). Its group is the most likely one.

![Mixture on the strength gap](../figures/cluster_mixture.png)

**What the figure shows**: the fold-4 training matches (histogram), the three fitted components and their sum. Dotted lines are the group boundaries.

**Findings**:
- The groups are contiguous intervals of the gap in every fold, with boundaries at about **0.60 and 1.36 goals per match**. In fold 4 the components are centred at 0.29, 0.92 and 1.66, holding 48%, 35% and 17% of training matches.
- **The groups are stable**: refitting with ten random seeds leaves 98–99% of matches in the same group.

![BIC and silhouette](../figures/cluster_model_selection.png)

**No natural clusters.** BIC strongly rejects a single component, but it keeps falling up to three to five components without a clear elbow. The gap has one skewed, half-normal-like distribution, and a Gaussian mixture needs several components only to fit that shape. The silhouette score (about 0.6) is uninformative here: cutting one variable into intervals always gives high silhouettes. The groups are therefore best read as **data-driven cut-points on the strength gap**, not as distinct kinds of match.

**Other ways of grouping lead to the same picture** (pooled test seasons):

| Grouping | Even: matches / market skill | Middle | Lopsided |
|---|---|---|---|
| GMM on \|`gd38_diff`\| (main) | 744 / 1.3% | 566 / 13.4% | 210 / 24.8% |
| Tertiles of \|`gd38_diff`\| | 524 / 0.7% | 529 / 7.5% | 467 / 19.8% |
| Earlier grouping: GMM on three gap variables, k by BIC, merged by rule | 413 / 0.7% | 670 / 6.8% | 437 / 19.2% |

The main grouping puts fewer matches in the lopsided group, so the contrast between groups is sharper, but all three show the same gradient. They agree on 69% (tertiles) and 59% (earlier grouping) of test matches.

### 5.2 How predictable each group is

![Predictability by group](../figures/q2_groups_predictability.png)

**What the figure shows**: skill against each group's own frequency baseline, for the market (black) and our final model (blue), with 95% bootstrap intervals; pooled test seasons.

| Group | Test matches | Home / Draw / Away | Frequency baseline | Market | Market skill | Final model | Model skill | Gap closed |
|---|---|---|---|---|---|---|---|---|
| Even | 744 | 42.7% / **29.4%** / 27.8% | 1.0830 | 1.0688 | **1.3%** [−0.1%, 2.7%] | 1.0788 | 0.4% | 30% |
| Middle | 566 | 44.3% / 24.2% / 31.4% | 1.0800 | 0.9358 | 13.4% | 0.9502 | 12.0% | 90% |
| Lopsided | 210 | 50.0% / **14.3%** / 35.7% | 0.9991 | 0.7514 | **24.8%** | 0.7568 | 24.3% | 98% |

**Findings**:
- **Outcome distributions differ significantly**: the draw rate falls from 29.4% to 14.3% (χ² test, p < 0.001).
- **Predictability differs even more**: in lopsided matches the market beats the frequency baseline by 24.8%, in even matches by only 1.3%, an interval that touches zero. Even the best-informed forecaster can barely predict evenly matched games.
- **Our model is nearly as good as the market where the gap is large** (98% of the gap closed in lopsided matches, 90% in middle ones) and has almost nothing to add in even matches. The remaining distance to the market sits in the middle and even groups.

### 5.3 Do the groups need their own models?

For every fold, group and model × feature set (the same grid as Question 1), a **group model** learns from that group's training matches, is tuned on that group's validation matches, and then predicts every test match. Each test match is then forecast in six ways:

| Way | Forecast |
|---|---|
| **Global** | the Question 1 model, trained on all matches |
| **Own group** | the model of the match's most likely group (the earlier "per-type" model) |
| **By membership** | p_even × even model + p_middle × middle model + p_lopsided × lopsided model |
| **Blend (fixed)** | 0.5 × global + 0.5 × by membership |
| **Blend with own group** | 0.5 × global + 0.5 × own group (the earlier analysis' blend) |
| **Blend (tuned)** | (1 − λ) × global + λ × by membership, with λ ∈ {0, 0.25, 0.5, 0.75, 1} chosen per fold on validation log loss |

The final model gets the same treatment: under each way, the average of the fold's five members. **The main contrasts, fixed before this analysis was run, are the final model's blend (fixed) and by-membership forecasts against its global forecast**, on all 1,520 test matches; every other model × feature cell is exploratory.

![Group models vs global](../figures/q2_groups_regimes.png)

**What the figure shows**: for the final model, each way's log loss minus the global log loss, with 95% intervals, on all matches and within each group. Right of zero means worse than global.

| Final model | Log loss | vs global |
|---|---|---|
| Global | **0.9864** | — |
| Own group | 0.9994 | +0.0130 [+0.0066, +0.0199] |
| By membership | 0.9961 | **+0.0097 [+0.0047, +0.0148]** |
| Blend (fixed) | 0.9899 | **+0.0035 [+0.0011, +0.0059]** |
| Blend with own group | 0.9907 | +0.0043 [+0.0012, +0.0075] |
| Blend (tuned) | 0.9897 | +0.0032 [+0.0000, +0.0066] |

**Findings**:
- **Group models make the final model worse.** Both main contrasts are significantly positive. The damage is largest in the lopsided group (+0.036 by membership), where the training sets are smallest (201–383 matches per fold), and absent in the even group.
- **A tuned blend weight does not rescue them.** The weight chosen on validation for the final model is 1, 0.25, 0.25 and 0 in folds 1–4: validation gives no stable signal that the group models help.
- **For logistic regression the differences are within noise.** On T features: global 0.9839, blend 0.9843, by membership 0.9873 (+0.0034 [−0.0017, +0.0083]). Over all 30 model × feature cells, the fixed blend is better than global in 14 and worse in 16; the by-membership forecast is worse in 24.
- **Why**: a group model sees fewer matches, and within a group the strength gap, the main predictor, varies much less. Flexible models such as the MLP and XGBoost on eight features (the final model's members) then overfit; simple models lose little but gain nothing. A global model already learns how outcomes change with the gap from all matches at once.

### 5.4 What makes a single match hard?

**Why five bins here, after three groups above.** The three groups come from the mixture and are the ones used for modelling in 5.3. They are unequal in size: the lopsided group has only 210 test matches. To describe how predictability changes along the gap, and to compare the market and our model at each step, we also split matches into five bins of roughly equal size (quintiles of the gap, with cut points from each fold's training and validation seasons). Each bin then holds about 300 test matches. Both splits show the same gradient. Question 3 uses the same five bins.

For each match, difficulty = the forecaster's log loss minus the frequency baseline's (below zero means the forecast helped on that match). A linear regression puts eight pre-match traits in at once, so each is judged with the others held fixed.

![Hard matches](../figures/q2_hard_matches.png)

**What the figure shows**: left, skill of the market and the final model by strength-gap quintile (cut points from each fold's training and validation seasons); right, the regression coefficients with bootstrap intervals.

| Strength gap bin (quintile) | Draw rate | Market vs baseline | Our model vs baseline |
|---|---|---|---|
| Bin 1 (closest teams) | 33% | +0.9% | −0.2% |
| Bin 2 | 26% | +0.6% | +0.2% |
| Bin 3 | 29% | +5.2% | +4.2% |
| Bin 4 | 21% | +17.1% | +15.7% |
| Bin 5 (widest gap) | 17% | +23.9% | +22.7% |

**Findings**:
- **The strength gap is the one clear factor.** A larger gap makes a match significantly easier for both the market (−0.082 per standard deviation [−0.113, −0.052]) and our model (−0.075 [−0.101, −0.049]).
- **The closest 40% of matches are close to unpredictable,** even for the market.
- **Other traits matter little.** Season stage, promoted clubs, rest days and form that contradicts long-run strength have no clear effect. A larger rating gap helps our model a little, and matches where the away side is stronger are a bit easier for the market.
- **Most of a single match's difficulty is luck**: the traits explain only 7–9% of it.

**Answer to Question 2**: matches with different strength gaps differ strongly in outcomes and even more in predictability, from almost none in even matches to a quarter of the baseline's log loss in lopsided ones. The differences form a continuous gradient rather than natural clusters, and they do not call for separate models: one global model that uses the gap as a feature is better than group models or blends.

---

## 6. Question 3: Where and Why Do We Fall Short of the Bookmakers?

All analyses use the final model and the market on the 1,520 test matches. Where matches are split by strength gap, we use the five bins of roughly equal size from Section 5.4, so that every bin has enough matches for a paired comparison.

![Model vs market](../figures/q3_vs_market.png)

**What the figure shows**: the log-loss gap by strength-gap quintile, who is right when model and market disagree, which traits drive the per-match gap (SHAP), and draw calibration by strength gap.

**Where is the gap?**

| Matches | Our model | Market | Gap (model − market) |
|---|---|---|---|
| All | 0.9864 | 0.9754 | **0.0110 [0.0027, 0.0198]** |
| Rounds 1–10 | 0.9924 | 0.9928 | −0.0004 [−0.0170, +0.0153] |
| Rounds 11–38 | 0.9843 | 0.9692 | **0.0151 [0.0051, 0.0248]** |
| Away team favoured | 1.0289 | 1.0092 | 0.0197 [−0.0002, +0.0390] |
| Home team favoured | 0.9682 | 0.9609 | 0.0072 [−0.0008, +0.0157] |

- **The whole gap comes after round 10.** In the first ten rounds our model and the market are level. A likely reason: during the season the market takes in injuries, line-ups and form that our data does not have, while early in the season both rely mainly on last season's strength.
- No strength-gap quintile shows a significant gap on its own; the shortfall is spread across them.

**Does the model know anything the market does not?** A logarithmic opinion pool, p ∝ p_model^a × p_market^b, is fitted on earlier test seasons and scored on later ones (1,140 matches). It is not better than the market alone (+0.0059 [−0.0009, +0.0131]); the model's weight is 0.28 [−0.12, 0.64], an interval that includes zero.

**When they disagree, who is right?** Mostly the market. When our model rates the home team much higher than the market does (48% vs 38%), the home team wins 38% of the time; when it gives the away team much less than the market (34% vs 45%), the away team wins 45% of the time.

**Can we tell in advance where the model will win?** An XGBoost model predicting the per-match gap from pre-match features (leave one test season out) has an out-of-sample R² of 0.003. SHAP values show the size of the disagreement and the season stage as the largest contributors, but the gap is essentially unpredictable.

**A shared blind spot: draws.** Both forecasters under-predict draws by about 4.5 points in the closest 20% of matches and over-predict them in the widest 20% (model by 6.2 points, market by 4.9). The draw error falls significantly with the strength gap for both (slopes −0.060 and −0.050).

**Answer to Question 3**: the market is better by about 0.011 in log loss, all of it after the first ten rounds, consistent with in-season information our data lacks. Public pre-match data add nothing the market does not already price, and both share the same under-reaction of draw probabilities to the strength gap.

---

## 7. Robustness Checks

This step does not retrain any model; it reuses the stored predictions.

### Results on all test matches and by season

| Forecast | 2012/13 | 2013/14 | 2014/15 | 2015/16 | Pooled |
|---|---|---|---|---|---|
| Frequency baseline (all matches) | 1.0786 | 1.0589 | 1.0666 | 1.0897 | 1.0735 |
| Frequency baseline (by group) | 1.0773 | 1.0544 | 1.0654 | 1.0840 | 1.0703 |
| Player ratings only (logistic regression F1) | 0.9850 | 0.9660 | 0.9965 | 1.0800 | 1.0069 |
| `gd38_diff` logit (global) | 0.9783 | 0.9488 | 0.9882 | 1.0345 | 0.9874 |
| **Final model (global)** | 0.9734 | 0.9466 | 0.9861 | 1.0396 | **0.9864** |
| Final model (group models, by membership) | 0.9805 | 0.9728 | 0.9921 | 1.0390 | 0.9961 |
| Final model (blend) | 0.9751 | 0.9576 | 0.9882 | 1.0388 | 0.9899 |
| Market | 0.9650 | 0.9329 | 0.9722 | 1.0316 | 0.9754 |

![Log loss by season](../figures/robustness_season_logloss.png)

**Findings**:
- **The group label itself carries a little information**: forecasting each match with its group's historical shares closes 3% of the gap (1.0703 vs 1.0735).
- **The final model beats the frequency baseline in every season and trails the market in every season**; the gap is smallest in 2015/16 (1.0396 vs 1.0316).
- **Lopsided group**: the models are far better than the frequency baseline and close to the market in every season (2015/16: 0.735 vs 0.733).
- **Middle group**: the market is best in three of four seasons.
- **Even group**: the ranking of methods changes from season to season; the differences are mostly noise.
- **The ratings-only model deteriorates markedly in 2015/16**: Leicester City won the title with middling squad ratings, which hurt the model that relies solely on ratings the most.

### Matchweek bootstrap

Matches in the same round may share common shocks, so we also resampled whole matchweeks (season × round). The intervals are nearly identical to the match-level ones, and every significance conclusion is unchanged, e.g. final model vs market 0.0110 [0.0022, 0.0201] and blend vs global +0.0035 [+0.0009, +0.0059].

![Bootstrap intervals](../figures/robustness_bootstrap_ci.png)

### Probability calibration

The predicted probabilities should agree with observed frequencies: among matches given a draw probability of about 30%, roughly 30% should end in a draw.

![Calibration curves](../figures/robustness_calibration.png)

**What the figure shows**: rows are the three groups, columns the home-win, draw and away-win probabilities. Predictions are split into five bins; the x-axis is the mean prediction in each bin and the y-axis the observed frequency with 95% intervals. Points on the dashed diagonal are well calibrated.

**Findings**:
- **Calibration is good overall**, especially in the middle and lopsided groups. The expected calibration error is 0.03–0.08 for our model and 0.02–0.06 for the market, which remains the best calibrated.
- **The even-group draw panel cannot be read**: there the model's draw probabilities barely vary (standard deviation 0.03), so the bins carry no information.
- **Home wins are over-predicted** in the even (46.4% predicted vs 42.7% actual) and middle groups (46.4% vs 44.3%). Home advantage declined over the period, from a 50.8% home-win rate in 2009/10 to 41.3% in 2015/16, and models trained on earlier seasons learned too large a home advantage.
- **Draws in lopsided matches are over-predicted** by our model (21.0% vs 14.3%) and, less, by the market (19.9%), the blind spot found in Question 3.

---

## 8. Conclusions and Limitations

**Main conclusions**:
1. **Public pre-match data close 89% of the gap between the frequency baseline and the market.** The final model, an ensemble of five models picked on validation, has a log loss of 0.9864 against 0.9754 for the market.
2. **Information matters more than the model.** The 38-match goal-difference gap carries almost all the signal; player ratings add nothing beyond it, and recent form adds nothing reliable. A one-variable logistic regression is level with the final model.
3. **Model choice and ensembling bring robustness rather than accuracy.** Tree ensembles fix the weaknesses of a single tree, flexible models gain little over logistic regression, and averaging the top five models protects against over-tuning to validation.
4. **Predictability depends on the strength gap.** Grouping matches on the key feature from Question 1 shows a steep gradient: evenly matched games are close to random for every forecaster, the market included, while lopsided games are largely predictable and our model nearly matches the market there.
5. **The gradient is continuous and does not call for separate models.** There are no natural clusters, and group models or blends do not beat one global model; for the final model they are significantly worse.
6. **The market's advantage is in-season information.** It is concentrated after round 10 and in middle and even matches; our model adds nothing the market lacks, and both under-react to the strength gap when pricing draws.

**Limitations**:
- **Limited sample size**: even with 1,520 test matches, paired differences between similar models have intervals of about ±0.002 to ±0.005; the lopsided group has only 210 test matches.
- **Restricted within-group range**: because groups are defined by the strength gap, variation in strength within each group is compressed, which partly explains why group models do worse.
- **Selection on validation is noisy**: validation picked F2 models while T models did better on test; the advantage of the top-5 over the top-3 ensemble is just significant.
- **Data gaps**: rest days ignore European and cup fixtures; FIFA ratings are updated slowly and do not reflect injuries; line-up news and substitutes are not available.
- **Temporal drift**: home advantage declined over the period, so models trained on earlier seasons systematically over-predict home wins.

**Future work**:
- **In-season information**: injuries, confirmed line-ups and fixture congestion target exactly where the market leads (after round 10, middle matches).
- **Time-decay weighting**: weight recent seasons more heavily to track the drift in home advantage.
- **Draw modelling**: a model that lets the draw probability respond more strongly to the strength gap, such as the ordinal logit or the Poisson / Dixon-Coles goals model in `src/extra_models.py`.

---

## Appendix A: Figure Index

| Figure | Content | Section |
|---|---|---|
| `q1_logloss_grid` | Log loss of every model and feature set, with the models picked on validation | 4 |
| `q1_layer_increments` | Feature-layer increments in both orders, with 95% intervals | 4 |
| `cluster_draw_vs_strength_gap` | Draw rate and market draw probability across deciles of the goal-difference gap | 5.1 |
| `cluster_mixture` | Three-component GMM on the strength gap (fold 4) | 5.1 |
| `cluster_model_selection` | BIC and silhouette by number of components | 5.1 |
| `cluster_gap_features` | Distributions and correlations of the three strength-gap variables | — |
| `cluster_definition_comparison` | Draw rate by group under three groupings | — |
| `cluster_segment_overview` | Outcome distributions and market skill by group | — |
| `cluster_test_seasons` | Draw rate by test season and group | — |
| `q2_groups_predictability` | Skill of the market and the final model by group | 5.2 |
| `q2_groups_regimes` | Final model with group models vs global, overall and by group | 5.3 |
| `q2_hard_matches` | Skill by strength-gap quintile and the difficulty regression | 5.4 |
| `q3_vs_market` | Gap by quintile, disagreement, SHAP, draw calibration | 6 |
| `robustness_season_logloss` | Log loss of the key forecasts by test season and group | 7 |
| `robustness_bootstrap_ci` | Match-level vs matchweek bootstrap intervals | 7 |
| `robustness_calibration` | Calibration curves | 7 |

## Appendix B: Reproduction

```bash
bash run_all.sh    # regenerates all results from database.sqlite in about 20 minutes
```

Code is in `src/`, figures in `figures/`, result tables in `report/tables/`, and intermediate data in `data/processed/`. See [`docs/technical_notes.md`](../docs/technical_notes.md) for every module and output.
