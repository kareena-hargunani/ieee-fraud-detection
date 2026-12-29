# Card Fraud Detection on IEEE-CIS: Maximizing PR-AUC on Future Transactions

This dataset (IEEE-CIS, Vesta e-commerce transactions) has fraud labels, so we can train supervised learning algorithms. Fraud is 3.5% of rows, so average precision is the metric: it rewards ranking the few fraudulent transactions. Fraud data often arrives without labels, though, so the project also runs a sensitivity analysis that ranks transactions with unsupervised algorithms. Labels are only used to score the unsupervised algorithms' performance. 

This project considers three important pieces: 
1. A time-forward validation scheme that matches deployment 
2. A model comparison: logistic regression baseline, LightGBM with default parameters, and tuned LightGBM
3. Feature engineering: can card-history features be built without a card ID, and do they help?

## Summary

- **Data:** 590,540 transactions over 182 days, 3.50% fraud, identity information for 24.4% of rows. Time is a relative offset in seconds.
- **Evaluation:** model selection happens inside the oldest 70% of time (413,378 rows) with three time-forward folds. The newest 30% (177,162 rows) was held out and scored once, on the tuned model only.
- **Best model:** LightGBM (tuned) on Vesta's columns, identity features, time features and native categorical columns, with no card-history features. Average precision on the development folds is 0.623 tuned (0.609 with default parameters). **Held-out average precision is 0.605** (ROC-AUC 0.920), at a fraud rate of 3.46% against 3.6% to 4.3% in the folds.
- **Baseline:** logistic regression with one-hot categoricals scores 0.469 on the same folds. Boosting is about 0.15 higher in every fold.
- **Card-history features and regime:** no combination of history set and pre-break regime beats `none` with all rows in every fold (12 combinations tested). History features lower average precision under the default regime.
- **Label delay:** all scores assume labels are known at scoring time. With an assumed 30-day delay, default development average precision falls from 0.609 to 0.512 (section C).
- **Unsupervised detectors (no labels):** an ensemble of isolation forest, K-means and PCA reaches average precision 0.217, about 5.4 times the fraud rate. About 2 times of that lift is the identity effect: 76% of rows have no identity record, and a rule that only flags rows with one scores 0.082.


## Data

Kaggle's IEEE-CIS Fraud Detection competition [1], `train_transaction.csv` and `train_identity.csv` only. 434 columns after joining: transaction amount, product code, card and address fields, email domains, Vesta's engineered C (counts), D (time deltas), M (match flags) and V (masked) columns, and 40 identity columns (device, browser, `id_*`). 

### Data Limitations

**Sparse location features.** Data has `addr1`, `addr2`, `dist1` and `dist2`, but they are masked or coarse, so they work as categories or rough signals, not as geography. The model therefore has to rely on behavior: amounts, timing, device, and email domain.

**Column meanings are masked.** Vesta anonymized its engineered columns (C, D, M and V). As a result,

- Predictions cannot be explained in business terms ("flagged because the cardholder is far from home"). The most that can be said is which masked columns drive the score.
- Features cannot be built from first principles on those columns. Without knowing what a column measures, there is no basis for designing a transformation of it (a rate, a ratio, a rolling window). 

Two related questions are handled elsewhere: how redundant these columns are with each other (see the EDA section) and whether they already contain card-history information (see the Results sections).

**`TransactionDT` has no calendar reference.** The competition describes it as a timedelta from a given reference datetime, not an actual timestamp [1]: the number of seconds since an unknown start date. The weekday, and whether a row falls near a holiday or a sale such as Black Friday, cannot be recovered. Both affect fraud patterns. Hour of day and day of week exist only as a relative clock. The pattern in them is still real (fraud rate by relative hour runs from 2.2% to 10.0% in the training window), but "hour 8" does not mean 8am anywhere, and fraud timing relative to a customer's local time of day is not recoverable.

Time is therefore usable for ordering rows and building time-forward splits, and for relative-clock features. It is not usable for calendar or holiday effects.

## Methodology

Each step states the question it answers and the decision it changes.

### 1. EDA (which columns and structure to design around)

| Script | Question | What it found |
|---|---|---|
| `eda.py` | What is the grain, coverage and missingness? | One row per transaction. Identity present for 24.4%. V columns fall into groups with identical missingness. |
| `time_eda.py` | Is the data stable over time? | A **regime break at week 4**: identity coverage drops from 56% to 25%, and fraud among identity rows jumps from 1.9% (week 3) to 9.2% (week 4). Fraud in rows without identity stay near 2%. |
| `category_diagnostic.py` | Which categorical columns carry signal, and how rare is too rare? | Fraud rate, Wilson intervals, information value and rare-level threshold sweeps, on the training window only. `card2` (IV 0.70) and `DeviceInfo` (0.64) rank highest. |
| `correlation_eda.py` | Which numeric columns say nearly the same thing? | Columns that are highly rank-correlated (an average $|\rho_{ab}|$ of at least 0.9 within a group, in either direction) are grouped. The script checks all numeric columns (amount, distances, C, D, V), but the model filters only the V columns: 339 V columns are reduced to 153 (see "Reducing redundant numeric columns" below). |
| `nesting_check.py` | Which columns are fixed within a `card1` group? | `card3` to `card6` and `card2` are nearly constant within `card1` (excess agreement over chance of 0.89 to 0.98). `addr1` is not (0.44). |

#### Reducing redundant numeric columns (correlation clustering)

There are 339 V columns, and a significant number of these are highly rank correlated. We use correlation clustering to reduce redundant numeric columns that dilute useful signal. 

- **Correlation:** On the training window, for every pair of `TransactionAmt`, `dist*`, C, D and V columns:

  1. Sort the non-missing values of each column from smallest to largest and give each value its position (1 for the smallest). Write $r_{a,i}$ for the rank of row $i$ in column $a$.
  2. Apply the correlation formula to the ranks. For columns $a$ and $b$, let $S$ be the rows where both are present, and compute

  $$\rho_{ab}=\frac{\sum_{i\in S}\left(r_{a,i}-\bar r_a\right)\left(r_{b,i}-\bar r_b\right)}{\sqrt{\sum_{i\in S}\left(r_{a,i}-\bar r_a\right)^2}\;\sqrt{\sum_{i\in S}\left(r_{b,i}-\bar r_b\right)^2}}$$

  where $\bar r_a$ and $\bar r_b$ are the means of the ranks over $S$. Pairs with fewer than 1,000 rows in $S$ are treated as not estimable.

  Each column is ranked once, using all of its available values. Under Spearman, a pair of columns would be re-ranked using only the rows where both values are present. We do not do this because the gain is minimal compared to the loss of efficiency. Ranks are used rather than original values because numeric columns have heavy tails.
- **Clustering:** the distance between two columns is $d_{ab}=1-|\rho_{ab}|$, so columns that move together, in either direction, are close. Hierarchical clustering with average linkage starts with every column alone and repeatedly merges the two closest groups, where the distance between two groups is the average of $d_{ab}$ over all pairs with one column in each. Merging stops when that average distance would exceed 0.1, which is an average $|\rho_{ab}|$ of 0.9. Because the 0.9 applies to the average, an individual pair inside a group can fall below 0.9. Pairs with fewer than 1,000 rows in $S$ are not estimable and get $d_{ab}=1$ (not similar).
- **Result, all numeric columns:** the 371 columns (`TransactionAmt`, `dist1`, `dist2`, 14 C, 15 D and 339 V) form 179 groups. C and D have only a few near-duplicates (14 C columns in 12 groups, 15 D columns in 11), and the amount and distance columns are each their own group. V is where the redundancy is: 339 columns in 155 groups, 76 of them single columns, the largest holding 19 V columns. Two groups mix families (each has 2 C columns and 19 V columns).
- **Representative:** One column per group is flagged as its representative based on the following rules: (1) the lowest share of missing values, then (2) the most central column (highest mean absolute correlation to the other members of its cluster), then (3) column order. Most multi-column V clusters tie on missing share, so rule (2) usually decides. 
- **What the model uses:** only the V columns are filtered. All C and D columns, `TransactionAmt`, `dist1` and `dist2` stay in the model, even where clustering found near-duplicates. In the two mixed groups the kept column is a C column (C8 and C7, which have no missing values), so those groups add no V column. 153 V columns remain.


### 2. Entity key for history features (a feature experiment: which card identifier, if any)

No ground-truth card ID exists, so we test whether we can create a card identifier.

**Start day.** We define start day as `TransactionDT/86400 - D1`, rounded to the nearest whole day. `TransactionDT` is seconds from an unknown reference point, so `TransactionDT/86400` is the transaction's day number. `D1` is a masked timedelta column in days. If `D1` were the days since the card was first used, then `TransactionDT/86400 - D1` would be the same date on every transaction of that card, which would let it separate cards that share a `card1` value. `D1`'s meaning is not documented, so `key_compare.py` tests this.

`key_compare.py` scores each candidate on three proxies: 
1. Group-size distribution
2. Purity gain: whether a key's groups are more internally consistent than a random split would be (defined below the table)
3. Validation coverage: what share of validation rows have at least 5 earlier transactions under the key

| Key | Built from | Number of keys | Median key size (row-weighted) | Validation rows with 5+ prior | Purity gain (min to max across the columns checked) |
|---|---|---|---|---|---|
| K1 | `card1` | 13,553 | 919 | 96.8% | n/a |
| K2 | K1 + `card2..6` | 14,893 | 838 | 96.3% | +0.00 to +0.00 |
| K3 | K2 + start day | 172,135 | 7 | 41.5% | +0.10 to +0.20 |
| K4 | K3 + `addr1` | 248,446 | 4 | 27.6% | +0.03 to +0.05 |
| K5 | K2 + `addr1` | 43,018 | 114 | 89.4% | +0.03 to +0.07 |

**What the purity gain column shows.** It tests whether the finer key's groups are real groups or arbitrary pieces. For one column that is not in the key (for example `DeviceInfo`):
1. Across all rows (with a value in that column, in groups with at least 3 such rows), find the share of rows that equal the most common value of their own group.
2. Compute the same share for a random split of the parent key's groups (the key in "Built from") into groups of the same sizes.
3. The gain is (1) minus (2), so it is a difference in shares. A gain near 0 means the key only chopped its parent's groups up. A positive gain means rows in the same group agree on that column more than chance.

Each cell gives the smallest and largest gain across the columns checked. A column is checked only if it is in neither the key nor its parent:

| Key | Columns checked |
|---|---|
| K1 | none (no parent) |
| K2 | email domain, `id_31`, `DeviceInfo`, `addr1`, start day |
| K3 | email domain, `id_31`, `DeviceInfo`, `addr1` |
| K4 | email domain, `id_31`, `DeviceInfo` |
| K5 | email domain, `id_31`, `DeviceInfo`, start day |

- `card2..6` do not split `card1` (they are nearly constant inside it).
- The start-day proxy `TransactionDT/86400 - D1` is not constant within a card group, so it cannot separate cards. 
- K3 is dropped because it splits ~590,000 rows into 172,135 groups, a median of 7 rows each. That is too fine to be useful: only 41.5% of validation rows have 5 or more earlier transactions on their key.
- Finer keys that look purest leave most validation rows with no history. Under K5, 89% of validation rows have 5+ earlier rows.

I carried K1 and K5 forward and tested them in the model.

### 3. Features

Two kinds of features are built on top of Vesta's columns: card history features and time features. High-cardinality categorical columns are passed to LightGBM as native categoricals.

#### Card history features (`card_features.py`)

These features describe how a transaction compares with the earlier activity of its card group, using the two keys carried forward, K1 (`card1`) and K5 (`card1+card2..6+addr1`). Features built on K1 are named `k1_*` and on K5 `k5_*`. The feature sets in the experiment are `none` (no history features), `k1`, `k5` and `k1_k5` (both). 

For each key, every feature uses only rows strictly earlier than the current row (ordered by `TransactionDT`, ties by `TransactionID`), and no labels:

- time since the previous row on the key; counts in the previous 1 hour, 24 hours, 7 days, 30 days
- two amount features, defined below
- for purchaser email domain, product code, device and browser (`id_31`; plus `addr1` for K1 only, since `addr1` is already part of K5): seen before, share of earlier rows, same as previous row

**Amount features.** For a transaction $i$ on a key, let $\ell_i=\log(1+\text{amount}_i)$, let $E_i$ be the earlier rows on the same key and $n_i=|E_i|$ their number. Then

$$\mu_i=\frac{1}{n_i}\sum_{j\in E_i}\ell_j,\qquad \sigma_i=\sqrt{\frac{1}{n_i}\sum_{j\in E_i}\ell_j^{2}-\mu_i^{2}},\qquad z_i=\frac{\ell_i-\mu_i}{\sigma_i},\qquad m_i=\ell_i-\max_{j\in E_i}\ell_j$$

- `logamt_z` is $z_i$: how many standard deviations this amount is above or below the key's earlier amounts. It is missing when $n_i<5$ or $\sigma_i\approx 0$ (all earlier amounts equal).
- `logamt_minus_prior_max` is $m_i$: positive when this is the largest amount the key has had. It is missing for the key's first row.

Features that do not depend on a key, and so are in every set including `none`, are hour, day of week, hour sine and cosine, a `pre_break` flag for weeks 0 to 3, and `has_identity`. 

#### Categorical columns (`ablation.py`)

`card2`, `card3`, `card5`, `addr1`, `addr2`, the email domains and the parsed device, OS and browser families are passed to LightGBM as categorical columns. Levels are coded as integers over all rows (no labels are used) and missing values are their own level. `card1` is not a model feature.

### 4. Model and evaluation (`ablation.py`)

- **Folds:** three time-forward folds inside the development window. Each fits on all rows up to a boundary and validates on the next slice. No random splits and no grouping by card.
- **Feature sets:** `none` (time features only, plus the common features below), `k1`, `k5`, `k1_k5`.
- **Common features in every set:** transaction amount, distances, C, D and 153 V representatives, identity numerics, low-cardinality codes, and the categorical columns described in section 3. `card1` is not a model feature.
- **Regimes for the pre-break weeks:** `all` (fit on everything), `all_flag` (plus the `pre_break` indicator), `post` (drop weeks 0 to 3).
- **Model:** gradient boosting with fixed hyperparameters. 
- **Metrics:** average precision (primary), ROC-AUC, and recall and precision at 1% and 5% alert rates.
- **Decision rule:** prefer a configuration only if its gain in average precision over the no-history baseline is positive in every fold. Otherwise treat it as no clear gain.

#### Why average precision is the primary metric

The use case is a review queue: analysts can look at a small share of transactions, and the model's job is to put the fraud at the top of the ranking.

- **Average precision (AP)** summarizes precision across recall levels.
- **ROC-AUC is still reported**, as a check that it directionally agrees with average precision, and for comparison with public results on this dataset.
- **Precision at a 1% alert rate and recall and precision at 5%** An alert rate of 1% or 5% means flagging the top-scored 1% or 5% of validation transactions for review. **Recall** is the share of all fraud that falls in the flagged set; **precision** is the share of the flagged set that is fraud. Recall at 1% is not shown: about 4% of transactions are fraud, so flagging 1% can catch at most 1/4 of the fraud even if every flag is correct. 5% does not cap below the fraud rate, so both recall and precision are informative.

### 5. Experimental design

The project varies three things.

| Axis | Levels | Question it answers |
|---|---|---|
| Model | logistic regression; LightGBM with default parameters; LightGBM tuned | How much do non-linear boosting and tuning add? |
| History features | `none`, `k1`, `k5`, `k1_k5` | Does card history add anything beyond Vesta's columns? |
| Regime | `all`, `all_flag`, `post` | Should the weeks before the week-4 break be fitted, flagged or dropped? |

Each configuration is scored on the same three time-forward folds. Folds are repeated measurements, and configurations are compared within a fold.

Categorical columns enter as one-hot columns for the logistic regression and as native LightGBM categoricals for the boosted model. 

| # | Model | History set | Regime |
|---|---|---|---|
| 1 | Logistic regression | `none` | `all` |
| 2 | LightGBM, default | `none` | `all` |
| 3 | LightGBM, default | `k1_k5` | `all` |
| 4 | LightGBM, tuned (scored once on the held-out set) | `none` | `all` |
| 5 | LightGBM, default (12 configurations) | `none`, `k1`, `k5`, `k1_k5` | `all`, `all_flag`, `post` |
| 6 | LightGBM, default, 30-day label delay | `none` | `all` |
| 7 | Isolation forest, K-means, PCA and their ensemble, (section D) | base and base + history | `all` |
| 8 | Logistic regression, LightGBM default and tuned: run time, size and dollar-weighted recall (section E) | `none` | `all` |

The tuning search chose its configuration using fold 1, so the tuned model's score on that fold is optimistic. The fair estimate of the tuning gain is from folds 0 and 2: about +0.011.

## Results

All numbers are on the development folds unless stated. 

### A. Models

| Model | AP (folds 0 / 1 / 2) | Mean AP | ROC-AUC | Precision at 1% | Recall / precision at 5% |
|---|---|---|---|---|---|
| Logistic regression, one-hot (C = 0.3) | 0.472 / 0.444 / 0.491 | 0.469 | 0.862 | 0.881 | 0.488 / 0.392 |
| LightGBM, default | 0.620 / 0.585 / 0.623 | 0.609 | 0.914 | 0.950 | 0.604 / 0.484 |
| LightGBM, tuned | 0.631 / 0.604 / 0.634 | 0.623 | 0.912 | 0.948 | 0.618 / 0.495 |

- **Boosting vs logistic:** +0.15 average precision in every fold (+0.158, +0.160, +0.143 for the tuned model). The most significant gap is recall at the 5% alert rate (recall 0.49 vs 0.62). At the 1% alert rate, precision is +0.07 (0.88 vs 0.95).
- **Logistic caveat:** `C` was tuned on fold 1 (0.003, 0.03, 0.3).
- **Tuning:** a two-stage random search. First, all 24 configurations are scored on the middle fold. Second, the top 5 configurations and the default are scored on all folds. The chosen configuration (1,000 trees, learning rate 0.05, 255 leaves, minimum 20 rows per leaf, row subsample 0.6, column subsample 0.9, no L2 penalty) beat default in every fold: +0.011, +0.019, +0.012. The search used fold 1, so the unbiased gain is the mean of folds 0 and 2, about +0.011.

**Held-out (newest 30%, scored once, tuned model):** average precision 0.605, ROC-AUC 0.920, precision 0.916 at a 1% alert rate, recall 0.642 and precision 0.444 at 5%. The held-out fraud rate is 3.46%, below the fold range of 3.6% to 4.3%; average precision falls with the fraud rate, so the gap from 0.623 is not purely overfitting. It also includes selection from the search and ordinary drift. The default model was not scored on the held-out data, so the held-out set does not test the tuning gain.

![Precision-recall and ROC curves for the tuned model on fold 2](eda_out/curves.png)

*Tuned model, fold 2 (fraud rate 4.2%), from `curves.py --tuned`. The orange points mark the top 1% and 5% of transactions by score. Precision falls from 0.94 to 0.52 between them, while the ROC curve moves from a false positive rate of about 0.07% to 2.5%.*

### B. History-feature experiment

The competition describes the C columns as counts (for example, how many addresses are associated with the payment card) and the D columns as time deltas (for example, days since a previous transaction), and says their actual meaning is masked [1]. That sounds like card-history information, but with the definitions masked it is a hypothesis, not a fact. In this section, we test whether history features add anything.

LightGBM with default parameters was run on all 12 combinations of history set (`none`, `k1`, `k5`, `k1_k5`) and regime (`all`, `all_flag`, `post`) on the same three folds. Mean average precision across the combinations runs from 0.603 to 0.613, against 0.609 for `none` with regime `all`. Per-fold results are in `eda_out/ablation_results_native_grid.csv`.

- **No configuration beats `none` with regime `all` in every fold,** so the decision rule keeps `none` and `all`. 
- **History features do not help.** Under regime `all`, `k1` and `k1_k5` are below `none` in every fold (means -0.006), and `k5` is below in two of three. Compared with `none` in the same regime, the sets under `all_flag` and `post` average between -0.005 and +0.002, and none is positive in every fold.
- **Regime does not matter either.** Adding the `pre_break` flag to `none` moves average precision by +0.0123, -0.0042 and -0.0030 across the folds, and dropping weeks 0 to 3 (`post`) by +0.0038, +0.0052 and -0.0099. Neither is consistent in sign.
- **Noise scale.** A change as small as adding one flag moves a fold by up to 0.012, so differences under about 0.01 in a single fold cannot be told apart from noise. With 11 comparisons against the baseline, one or two would pass the every-fold rule by chance (each has about a 1-in-8 chance); none did.
- **Redundancy with Vesta's columns.** With the C, D and V columns removed, default-LightGBM average precision falls from 0.609 to 0.381 (mean over folds, regime `all`), so those columns carry most of the signal. In that reduced model `k1_k5` adds +0.009 average precision, positive in every fold (+0.0091, +0.0093, +0.0086), where with C, D and V present it lowers it by 0.006. The history features carry a little signal, but C, D and V already supply it. C, D, and V were removed together, so the test does not say which one carries it (`eda_out/ablation_results_noCDV.csv`).

### C. Label delay (sensitivity)

Fraud labels arrive after a delay, so at scoring time the most recent transactions have no label yet. `--gap-days 30` drops the 30 days before each validation slice from the fit window. The 30 days is an assumed illustration, not a documented delay. Default LightGBM, `none`, regime `all`:

| Fold | Fit rows (no delay / 30-day delay) | AP (no delay / 30-day delay) | Change |
|---|---|---|---|
| 0 | 206,689 / 110,123 | 0.620 / 0.507 | -0.113 |
| 1 | 275,585 / 184,745 | 0.585 / 0.476 | -0.109 |
| 2 | 344,481 / 248,025 | 0.623 / 0.552 | -0.071 |
| Mean | | 0.609 / 0.512 | -0.098 |

- For default LightGBM, mean ROC-AUC falls from 0.914 to 0.867, precision at 1% from 0.950 to 0.930, and recall and precision at 5% from 0.604 and 0.484 to 0.519 and 0.416.
- The drop is large in every fold, about two thirds of the 0.15 gap between logistic regression and boosting. It has two causes this run cannot separate: 28% to 47% fewer fit rows, and older fit data. Fold 0's fit window ends roughly a week after the week-4 break, so it sees almost none of the later regime.
- Development and held-out scores elsewhere in this README assume labels are known immediately, so they overstate performance for a system with delayed labels.

### D. Unsupervised detectors (no labels)

When fraud labels are unavailable or arrive late, can scores built without labels rank fraud? Labels are used only to score the detectors on validation rows. Every setting was fixed in advance, and nothing was tuned on the labels.

- **Detectors,** fitted on each fold's fit rows: isolation forest (200 trees; score is how easily a row is isolated), K-means (20 clusters; score is the distance to the nearest centre) and PCA (30 components; score is the reconstruction error).
- **Ensemble:** the mean of the three detectors' percentile ranks within the validation slice, with equal weights. The ranks use the slice's own score distribution but no labels; a live system would rank against a reference set.
- **Feature spaces:** `base` is the numeric Vesta columns plus hour and weekday; `hist` adds the card-history features. Preprocessing is median imputation, a quantile transform to a normal and clipping at ±5, fitted on the fit rows.
- **Identity rows:** 76% of rows have no identity record, so the 11 identity columns are missing for them. Detectors are fitted once across both groups.
- **Regimes:** only `all` was run. The week-4 break could be detected without labels (it is a change in identity coverage), but restricting the fit rows was not tested for the detectors.

Mean over three folds (fraud rate 4.0%):

| Score | AP | Lift vs random | ROC-AUC | Recall at 5% |
|---|---|---|---|---|
| Random (fraud rate) | 0.040 | 1.0x | | 0.050 |
| Transaction amount | 0.045 | 1.1x | 0.49 | 0.072 |
| "Has an identity record" | 0.082 | 2.0x | 0.68 | 0.131 |
| Isolation forest, base | 0.204 | 5.1x | 0.79 | 0.319 |
| K-means, base | 0.204 | 5.1x | 0.77 | 0.306 |
| PCA, base | 0.183 | 4.6x | 0.77 | 0.308 |
| Ensemble, base | 0.217 | 5.4x | 0.79 | 0.327 |
| Ensemble, base + history | 0.217 | 5.4x | 0.80 | 0.325 |

- **Without labels the ranking is about 5 times better than chance,** but well below the supervised model (0.623, which uses labels).
- **The ensemble marginally beats the isolation forest:** +0.014 average precision (0.217 vs 0.204). It is higher in folds 0 and 2 and lower in fold 1 (0.175 vs 0.180), and its ROC-AUC is no higher (0.786 vs 0.789), so treat the two as comparable.
- **Part of the lift is the identity effect.** Flagging rows that have an identity record scores 0.082 (2.0 times random), because those rows carry more fraud. Inside each group the detectors still rank 2.4 to 3.0 times better than that group's own fraud rate (identity rows 11.6%, other rows 2.25%); the ensemble gets 2.8 times in both.
- **Transaction amount alone is no better than random,** so the detectors are not just ranking by size.
- **Card-history features add little:** the ensemble scores 0.217 with or without them, the isolation forest gains 0.003 and K-means loses 0.032.

### E. Runtime and dollar-weighted recall

A deployed model has a latency budget and a retraining cost, and fraud losses are measured in dollars, so this section puts those next to average precision. Times come from the last fold (344,481 fit rows, 68,897 scored rows) on one laptop, with all threads for fitting and batch scoring and one thread for single-row scoring; read the ratios, not the absolute values. Building the features and the card-history lookup a real-time system would need are not timed. Dollar-weighted recall is the share of fraud dollars (`TransactionAmt` of fraud rows) in the top 1% or 5% of scores; recall figures are means over the three folds.

| Model | Fit (s) | Batch scoring (ms per 1,000 rows) | Single-row scoring (ms) | Model size (MB) | Recall at 5% | Dollar recall at 1% | Dollar recall at 5% |
|---|---|---|---|---|---|---|---|
| Logistic regression | 42 | 18 | n/a | 0.4 | 0.488 | 0.136 | 0.381 |
| LightGBM, default | 22 | 8.7 | 0.25 | 3.8 | 0.604 | 0.155 | 0.522 |
| LightGBM, tuned | 62 | 31 | 0.37 | 29 | 0.618 | 0.163 | 0.543 |

- **Tuning costs 2.8 times the fit time, 3.6 times the batch scoring time and 7.6 times the model size** (1,000 trees and 255 leaves against 500 and 63). It buys +0.014 average precision, +0.021 dollar recall at a 5% alert rate and +0.008 at 1%. In absolute terms the cost is small here (about 40 extra seconds per refit; one row scores in 0.37 ms against 0.25 ms), so it would matter only under a tight latency or memory budget.
- **Fraud dollars are harder to catch than fraud cases.** At a 5% alert rate the default model catches 60% of fraud cases but 52% of fraud dollars, and at 1% it catches 24% of cases but 16% of dollars. The fraud cases caught are therefore smaller on average than those missed. The models rank by fraud probability, not by amount.

## Key Design Decisions

1. **Time-ordered split, no random split.** Random splits leak a card's future into its past. The newest 30% is held out and run once, after a configuration is chosen.
2. **The same card can appear in both training and validation.** 98.8% of validation rows come from a `card1` that is also in the training window, as they would in deployment. Holding out whole cards (a grouped split) would test the model on cards it has never seen, which is not what it faces when deployed.
3. **History features use strictly earlier rows and no labels.** The same function applies to train, validation and test rows.
4. **Raw columns always stay in the model.** Engineered sets are added on top, so every comparison is against a strong baseline.
5. **The decision rule was fixed before the runs.** A gain counts only if it is positive in every fold.
6. **The key was tested, not assumed.** Several plausible refinements failed on coverage or stability, and the report keeps that evidence.

## Known Limitations

1. **No cardholder ID.** `card1` and `k5` are groups, not verified holders, so the features are group-level behavior. A few hundred `card1` groups hold most of the rows.
2. **Three folds** give a rough picture of uncertainty. Gains of about 0.01 are consistent in sign but small against fold-to-fold swings.
3. **Left-censoring.** History starts at the first row of the data, so early rows have no history, and validation rows have more of it than training rows. Fraud rate rises with the number of earlier transactions on the same `card1` (2.30% with none to 3.79% with 25 or more), partly for this reason.
4. **Label delay.** Reported scores treat labels in the fit window as known at scoring time. With an assumed 30-day delay (`--gap-days 30`) default average precision falls from 0.609 to 0.512 (section C), and the held-out score has the same optimism. The 30 days is an illustration; the dataset does not document the true delay.
5. **V representatives** are chosen from the same training window as everything else, with no labels (see the clustering section). Clusters are formed at an average $|\rho_{ab}|$ threshold of 0.9, which is a judgment call and was not tuned.
6. **Low-cardinality categoricals are integer codes in LightGBM.** `ProductCD`, `card4`, `card6`, `DeviceType` and the `M` and `id` flag columns enter the boosted model as numeric codes, so it treats them as ordered. That is probably minor for trees and was not tested; the logistic regression one-hot encodes them.
7. **Masked columns** limit interpretation.
8. **The tuned configuration was selected on the middle fold,** so its development-fold average precision is optimistic.

## Setup

Python 3, then `pip install -r requirements.txt` (numpy, pandas, scipy, scikit-learn, pyarrow, lightgbm, matplotlib). Download `train_transaction.csv` and `train_identity.csv` from the [Kaggle competition](https://www.kaggle.com/c/ieee-fraud-detection/data) into the project folder. The data is not committed.

## Usage

Run from the project folder, in this order:

```bash
python3 -I eda.py --transaction train_transaction.csv --identity train_identity.csv --out eda_out/eda_basic
python3 -I time_eda.py --transaction train_transaction.csv --identity train_identity.csv --out eda_out/time
python3 -I category_diagnostic.py --transaction train_transaction.csv --identity train_identity.csv --preset all --out eda_out/category_diagnostic
python3 -I correlation_eda.py --transaction train_transaction.csv --out eda_out          # writes corr_column_stats.csv, which the ablation reads
python3 -I nesting_check.py --transaction train_transaction.csv --identity train_identity.csv --out eda_out/category_diagnostic
python3 -I key_compare.py --transaction train_transaction.csv --identity train_identity.csv --out eda_out/keys

# history features, then the ablation
python3 -I card_features.py --transaction train_transaction.csv --identity train_identity.csv --out eda_out --check-leak
python3 -I ablation.py --transaction train_transaction.csv --identity train_identity.csv --out eda_out --quick     # smoke run
python3 -I ablation.py --transaction train_transaction.csv --identity train_identity.csv --out eda_out             # full
python3 -I ablation.py --transaction train_transaction.csv --identity train_identity.csv --out eda_out --regimes all --drop-groups C D --tag noCD

# logistic-regression baseline (one-hot categoricals), same folds and metric
python3 -I baseline_logreg.py --transaction train_transaction.csv --identity train_identity.csv --out eda_out

# tuning search, then a replay of the chosen configuration on the development folds
python3 -I tune.py --transaction train_transaction.csv --identity train_identity.csv --out eda_out
python3 -I tune.py --transaction train_transaction.csv --identity train_identity.csv --out eda_out --replay

# precision-recall and ROC curves for one fold, tuned model (writes eda_out/curves.png)
python3 -I curves.py --transaction train_transaction.csv --identity train_identity.csv --out eda_out --tuned

# unsupervised detectors and their ensemble (no labels used to fit)
python3 -I unsupervised.py --transaction train_transaction.csv --identity train_identity.csv --out eda_out

# run time, model size and dollar-weighted recall (needs eda_out/tune_best.json)
python3 -I timing.py --transaction train_transaction.csv --identity train_identity.csv --out eda_out

# once, after choosing a configuration (held-out evaluation of the tuned model)
python3 -I tune.py --transaction train_transaction.csv --identity train_identity.csv --out eda_out --final
```


## Project Structure

```
ieee-fraud-detection/
├── eda.py                  # Grain, coverage, missingness
├── time_eda.py             # Regime break, hour and weekday profiles, card overlap
├── category_diagnostic.py  # Fraud rate by category, information value, rare-level sweeps
├── correlation_eda.py      # Rank correlation between numeric columns, clusters of near-duplicates
├── nesting_check.py        # How much each column is fixed within a card1 group
├── key_compare.py          # Entity-key ladder: group size, purity, coverage
├── card_features.py        # Leakage-safe history features for k1 and k5
├── ablation.py             # Time-forward ablation, final evaluation
├── tune.py                 # Hyperparameter search, replay and the single held-out run
├── curves.py               # Precision-recall and ROC curves for one fold
├── unsupervised.py         # Label-free detectors and their ensemble
├── timing.py               # Run time, model size and dollar-weighted recall
├── baseline_logreg.py      # Logistic-regression baseline on the same folds
├── export_sample.py        # Small sample export for inspection
└── eda_out/                # Generated output; only the result files cited in this README are committed
```

## References

1. IEEE-CIS Fraud Detection, Kaggle competition and data description (data provided by Vesta Corporation): https://www.kaggle.com/c/ieee-fraud-detection/data
