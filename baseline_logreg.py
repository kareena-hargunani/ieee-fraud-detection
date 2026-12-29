#!/usr/bin/env python3
"""Logistic-regression baseline for the IEEE-CIS fraud project, scored on the same time-forward folds as ablation.py.

Purpose: show how much of the gradient-boosting model's average precision (AP) comes from the model and how much any
reasonable model gets from these columns. A linear model cannot take missing values or categories directly, so the
preprocessing is part of the model:
  * numeric columns: quantile-transformed to a normal shape (the C, D and V columns are heavy-tailed), missing values
    set to the median (0 after the transform) with a missing-indicator column per column that has missing values;
  * categorical columns (the low-cardinality codes, plus card2, card3, card5, addr1, addr2, email domains, device,
    OS and browser families): one-hot encoded, levels with fewer than --min-count rows pooled into 'infrequent';
  * L2 regularisation; the strength C is chosen from --c-grid by AP on the screening fold (the middle fold), then
    all folds are scored with that C. Choosing C on a fold that is also reported is optimistic for the baseline.

Outputs (in --out): baseline_logreg_results<tag>.csv (every C on the screening fold, then every fold at the chosen C)
Usage: python3 -I baseline_logreg.py --transaction train_transaction.csv --identity train_identity.csv --out eda_out
       options: --set none --regime all --c-grid 0.003 0.03 0.3 --min-count 100 --quick
"""
import argparse
import os
import sys
import time
import warnings

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd

import ablation as ab


class LogReg:
    """sklearn-style wrapper: preprocessing + logistic regression on the array that ablation.run_config builds."""

    def __init__(self, C, cat_idx, min_count, seed):
        self.C, self.cat_idx, self.min_count, self.seed = C, list(cat_idx), min_count, seed

    def fit(self, X, y, categorical_feature=None):
        from sklearn.compose import ColumnTransformer
        from sklearn.impute import SimpleImputer
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import OneHotEncoder, QuantileTransformer
        cats = set(self.cat_idx)
        num_idx = [i for i in range(X.shape[1]) if i not in cats]
        num = Pipeline([("q", QuantileTransformer(n_quantiles=200, output_distribution="normal", subsample=200_000,
                                                 random_state=self.seed)),
                        ("i", SimpleImputer(strategy="constant", fill_value=0.0, add_indicator=True,
                                            keep_empty_features=True))])
        cat = OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=self.min_count, sparse_output=True)
        self.pre = ColumnTransformer([("num", num, num_idx), ("cat", cat, self.cat_idx)], sparse_threshold=1.0)
        Z = self.pre.fit_transform(X)
        self.clf = LogisticRegression(C=self.C, max_iter=300, solver="lbfgs")
        self.clf.fit(Z, y)
        self.n_features_ = Z.shape[1]
        return self

    def predict_proba(self, X):
        return self.clf.predict_proba(self.pre.transform(X))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--transaction", required=True)
    ap.add_argument("--identity", required=True)
    ap.add_argument("--out", default="eda_out")
    ap.add_argument("--train-frac", type=float, default=0.7)
    ap.add_argument("--fit-frac", type=float, default=0.5)
    ap.add_argument("--folds", type=int, default=3)
    ap.add_argument("--screen-fold", type=int, default=None, help="fold used to choose C; default the middle fold")
    ap.add_argument("--set", default="none")
    ap.add_argument("--regime", default="all")
    ap.add_argument("--c-grid", type=float, nargs="*", default=[0.003, 0.03, 0.3])
    ap.add_argument("--min-count", type=int, default=100, help="one-hot levels with fewer rows are pooled")
    ap.add_argument("--n-jobs", type=int, default=-1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--drop-groups", nargs="*", default=[], choices=["C", "D", "V"])
    ap.add_argument("--tag", default="")
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    sfx = f"_{a.tag}" if a.tag else ""
    warnings.filterwarnings("ignore")
    if a.quick:
        a.c_grid = a.c_grid[:2]

    df, base, cat_cols, sets, need = ab.load(a)
    y = df["isFraud"].to_numpy(int)
    dt = df["TransactionDT"].to_numpy()
    dev = np.flatnonzero(dt <= np.quantile(dt, a.train_frac))
    dd = dt[dev]
    bounds = np.quantile(dd, [a.fit_frac + (1 - a.fit_frac) * j / a.folds for j in range(a.folds + 1)])
    bounds[-1] = dd.max()
    code_idx = [i for i, c in enumerate(base.columns) if c.endswith("_code")]
    n_cat = len(cat_cols)
    state = {"C": None}

    def make(seed, n_jobs):
        # run_config appends the high-cardinality columns last, as integer codes
        def build_model():
            return model_factory(seed)
        return build_model(), "logreg"

    def model_factory(seed):
        class Late(LogReg):
            def fit(self, X, y, categorical_feature=None):
                self.cat_idx = code_idx + list(range(X.shape[1] - n_cat, X.shape[1]))
                return super().fit(X, y, categorical_feature)
        return Late(state["C"], [], a.min_count, seed)

    ab.make_model = make

    def fold_pos(j):
        fit = dev[dt[dev] <= bounds[j]]
        val = dev[(dt[dev] > bounds[j]) & (dt[dev] <= bounds[j + 1])]
        return fit, val

    rows = []
    sj = a.screen_fold if a.screen_fold is not None else a.folds // 2
    fit, val = fold_pos(sj)
    t0 = time.time()
    print(f"logistic regression, one-hot categoricals; set {a.set}; regime {a.regime}; screening fold {sj}; grid {a.c_grid}")
    for C in a.c_grid:
        state["C"] = C
        m, model, names, _ = ab.run_config(df, base, cat_cols, sets, a.set, a.regime, fit, val, y, a)
        rows.append({"stage": "screen", "fold": sj, "C": C, "n_features": model.n_features_, **m})
        print(f"[{(time.time() - t0) / 60:5.1f} min] C={C:<7} AP={m['AP']:.4f} AUC={m['AUC']:.4f} features after encoding {model.n_features_:,}")
    best = max((r for r in rows if r["stage"] == "screen"), key=lambda r: r["AP"])["C"]
    state["C"] = best
    print(f"chosen C = {best}")
    for j in range(a.folds):
        fit, val = fold_pos(j)
        m, model, names, _ = ab.run_config(df, base, cat_cols, sets, a.set, a.regime, fit, val, y, a)
        rows.append({"stage": "final", "fold": j, "C": best, "n_features": model.n_features_, **m})
        print(f"[{(time.time() - t0) / 60:5.1f} min] fold {j} C={best} AP={m['AP']:.4f} AUC={m['AUC']:.4f} "
              f"recall@1%={m['recall@1%']:.3f} recall@5%={m['recall@5%']:.3f}")
    res = pd.DataFrame(rows)
    res.round(5).to_csv(os.path.join(a.out, f"baseline_logreg_results{sfx}.csv"), index=False)
    fin = res[res.stage == "final"]
    print(f"mean over folds: AP={fin.AP.mean():.4f} AUC={fin.AUC.mean():.4f}")
    print(f"wrote baseline_logreg_results{sfx}.csv to {a.out}/")


if __name__ == "__main__":
    main()
