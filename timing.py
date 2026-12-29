#!/usr/bin/env python3
"""Runtime and dollar-weighted recall for the fraud project's three models.

Purpose: a model is chosen on average precision, but a deployed fraud model also has a latency budget, a retraining cost
and a dollar loss. This script puts those next to the accuracy numbers so the +0.011 average precision from tuning can be
weighed against what it costs. Question answered: is the tuned model worth its extra fit and scoring time, and does it
catch more fraud dollars, not only more fraud cases?

Models (same features and the same time-forward folds as ablation.py, history set `none`, regime `all`):
  logreg    logistic regression, one-hot categoricals, C from --logreg-c (baseline_logreg.py chose 0.3)
  default   LightGBM with the default parameters
  tuned     LightGBM with the parameters in tune_best.json (written by tune.py)

Per model and fold it records:
  fit_s                 wall-clock seconds for model.fit (for logreg this includes the preprocessing pipeline)
  score_ms_per_1000     batch scoring time per 1,000 validation rows (median of --repeats), all threads
  single_row_ms_p50/p95 scoring one row at a time on one thread, as a real-time system would (--single-rows rows)
  model_mb, n_trees     pickled model size; number of trees (LightGBM) or encoded features (logreg)
  AP, AUC               as elsewhere
  recall@1%, recall@5%  share of fraud CASES in the top 1% / 5% of scores
  dollar_recall@1%, dollar_recall@5%
                        share of fraud DOLLARS (TransactionAmt of fraud rows) in the top 1% / 5% of scores

Timing is machine-dependent, so read the ratios between models, not the absolute numbers. Single-row times include
Python call overhead, which is a floor for any real deployment. Building the feature matrix is not timed, and neither
is the card-history lookup that a real-time system would need.

Outputs (in --out): timing_results<tag>.csv (every model and fold), timing_summary<tag>.csv (one row per model:
accuracy averaged over folds; times from --time-fold, default the last fold, which has the most fit rows)
Usage: python3 -I timing.py --transaction train_transaction.csv --identity train_identity.csv --out eda_out
       options: --models logreg default tuned --set none --regime all --logreg-c 0.3 --repeats 3 --single-rows 200 --time-fold 2 --quick --tag
"""
import argparse
import json
import os
import pickle
import sys
import time
import warnings

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd

import ablation as ab
import baseline_logreg as bl
import tune


class Timed:
    """Wraps a model: times fit and keeps the validation matrix so scoring can be timed again afterwards."""

    def __init__(self, inner):
        self.inner, self.fit_s, self.X = inner, None, None

    def fit(self, X, y, categorical_feature=None):
        t = time.perf_counter()
        self.inner.fit(X, y, categorical_feature=categorical_feature)
        self.fit_s = time.perf_counter() - t
        return self

    def predict_proba(self, X):
        self.X = X
        return self.inner.predict_proba(X)


def model_bytes(inner):
    """Pickled size of the fitted model. The logreg wrapper is a local class, so its fitted parts are pickled instead."""
    if hasattr(inner, "pre"):
        return len(pickle.dumps((inner.pre, inner.clf)))
    return len(pickle.dumps(inner))


def dollar_recall(y, p, amt, q):
    """Share of fraud dollars among the top q of scores."""
    top = np.argsort(-p, kind="stable")[:max(1, int(len(y) * q))]
    return float(amt[top][y[top] == 1].sum() / amt[y == 1].sum())


def score_times(model, repeats, n_single, seed):
    X, inner = model.X, model.inner
    batch = []
    for _ in range(repeats):
        t = time.perf_counter()
        inner.predict_proba(X)
        batch.append(time.perf_counter() - t)
    ms_per_1000 = float(np.median(batch)) * 1000 / (len(X) / 1000)
    if hasattr(inner, "set_params"):
        inner.set_params(n_jobs=1)
    idx = np.random.default_rng(seed).choice(len(X), size=min(n_single, len(X)), replace=False)
    one = []
    for i in idx:
        t = time.perf_counter()
        inner.predict_proba(X[i:i + 1])
        one.append(time.perf_counter() - t)
    one = np.array(one) * 1000
    return ms_per_1000, float(np.median(one)), float(np.percentile(one, 95))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--transaction", required=True)
    ap.add_argument("--identity", required=True)
    ap.add_argument("--out", default="eda_out")
    ap.add_argument("--train-frac", type=float, default=0.7)
    ap.add_argument("--fit-frac", type=float, default=0.5)
    ap.add_argument("--folds", type=int, default=3)
    ap.add_argument("--set", default="none")
    ap.add_argument("--regime", default="all")
    ap.add_argument("--models", nargs="+", default=["logreg", "default", "tuned"], choices=["logreg", "default", "tuned"],
                    help="which models to time; 'default' is needed for the ratio columns")
    ap.add_argument("--logreg-c", type=float, default=0.3)
    ap.add_argument("--min-count", type=int, default=100)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--single-rows", type=int, default=200)
    ap.add_argument("--time-fold", type=int, default=None, help="fold whose times go in the summary; default the last")
    ap.add_argument("--n-jobs", type=int, default=-1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--drop-groups", nargs="*", default=[], choices=["C", "D", "V"])
    ap.add_argument("--tag", default="")
    ap.add_argument("--quick", action="store_true", help="fit on every 3rd fit row (fast smoke run)")
    a = ap.parse_args()
    sfx = f"_{a.tag}" if a.tag else ""
    warnings.filterwarnings("ignore")

    best_path = os.path.join(a.out, f"tune_best{sfx}.json")
    info = json.load(open(best_path))
    if info.get("set") != a.set or info.get("regime") != a.regime:
        print(f"note: tune_best.json was chosen with set={info.get('set')}, regime={info.get('regime')}; "
              f"timing uses set={a.set}, regime={a.regime} for every model")

    df, base, cat_cols, sets, need = ab.load(a)
    y = df["isFraud"].to_numpy(int)
    dt = df["TransactionDT"].to_numpy()
    amt = df["TransactionAmt"].to_numpy(float)
    dev = np.flatnonzero(dt <= np.quantile(dt, a.train_frac))
    bounds = np.quantile(dt[dev], [a.fit_frac + (1 - a.fit_frac) * j / a.folds for j in range(a.folds + 1)])
    bounds[-1] = dt[dev].max()
    code_idx = [i for i, c in enumerate(base.columns) if c.endswith("_code")]
    n_cat = len(cat_cols)
    tf = a.time_fold if a.time_fold is not None else a.folds - 1

    def make_logreg(seed):
        class Late(bl.LogReg):
            def fit(self, X, y, categorical_feature=None):
                self.cat_idx = code_idx + list(range(X.shape[1] - n_cat, X.shape[1]))
                return super().fit(X, y, categorical_feature)
        return Late(a.logreg_c, [], a.min_count, seed)

    factories = {
        "logreg": lambda seed, nj: (make_logreg(seed), "logreg"),
        "default": lambda seed, nj: (tune.build(tune.default_params(), seed, nj), "lightgbm"),
        "tuned": lambda seed, nj: (tune.build(info["params"], seed, nj), "lightgbm"),
    }
    current = {"name": None}
    ab.make_model = lambda seed, nj: (Timed(factories[current["name"]](seed, nj)[0]), "timed")

    rows = []
    t0 = time.time()
    print(f"models {a.models}; set {a.set}; regime {a.regime}; folds {a.folds}; timing fold {tf}; "
          f"cpus {os.cpu_count()}; n_jobs {a.n_jobs}")
    for name in a.models:
        current["name"] = name
        for j in range(a.folds):
            fp = dev[dt[dev] <= bounds[j]]
            vp = dev[(dt[dev] > bounds[j]) & (dt[dev] <= bounds[j + 1])]
            if a.quick:
                fp = fp[::3]
            m, model, _, _ = ab.run_config(df, base, cat_cols, sets, a.set, a.regime, fp, vp, y, a)
            p, yv, av = ab.LAST["p"], y[vp], amt[vp]
            ms1000, p50, p95 = score_times(model, a.repeats, a.single_rows, a.seed)
            inner = model.inner
            row = {"model": name, "fold": j, "n_fit": len(fp), "n_val": len(vp), "fit_s": round(model.fit_s, 2),
                   "score_ms_per_1000": round(ms1000, 2), "single_row_ms_p50": round(p50, 3),
                   "single_row_ms_p95": round(p95, 3),
                   "model_mb": round(model_bytes(inner) / 1e6, 2),
                   "n_trees": inner.booster_.num_trees() if hasattr(inner, "booster_") else np.nan,
                   "n_features_encoded": getattr(inner, "n_features_", np.nan),
                   **m,
                   "dollar_recall@1%": dollar_recall(yv, p, av, 0.01), "dollar_recall@5%": dollar_recall(yv, p, av, 0.05)}
            rows.append(row)
            print(f"[{(time.time() - t0) / 60:5.1f} min] {name:8s} fold {j}: AP={m['AP']:.4f} "
                  f"recall@5%={m['recall@5%']:.3f} dollar_recall@5%={row['dollar_recall@5%']:.3f} "
                  f"fit {row['fit_s']:.0f}s score {ms1000:.0f} ms/1000 rows, one row {p50:.2f} ms")
    res = pd.DataFrame(rows)
    res.round(5).to_csv(os.path.join(a.out, f"timing_results{sfx}.csv"), index=False)

    acc = res.groupby("model", sort=False)[["AP", "AUC", "recall@1%", "recall@5%", "dollar_recall@1%", "dollar_recall@5%"]].mean()
    tim = res[res.fold == tf].set_index("model")[["n_fit", "fit_s", "score_ms_per_1000", "single_row_ms_p50",
                                                   "single_row_ms_p95", "model_mb", "n_trees"]]
    summ = acc.join(tim)
    if "default" in summ.index:
        for c in ("fit_s", "score_ms_per_1000", "single_row_ms_p50", "model_mb"):
            summ[c + "_x_default"] = summ[c] / summ.loc["default", c]
    summ.round(4).to_csv(os.path.join(a.out, f"timing_summary{sfx}.csv"))
    pd.set_option("display.width", 250, "display.max_columns", 30)
    print("\nSUMMARY (accuracy = mean over folds; times from fold %d)" % tf)
    print(summ.round(3).to_string())
    print(f"\nwrote timing_results{sfx}.csv and timing_summary{sfx}.csv to {a.out}/")


if __name__ == "__main__":
    main()
