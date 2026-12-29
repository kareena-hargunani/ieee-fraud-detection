#!/usr/bin/env python3
"""Unsupervised fraud detection for the IEEE-CIS project, on the same time-forward folds as ablation.py.

Purpose: when fraud labels are not available (or arrive late), can scores learned WITHOUT labels rank fraud above chance?
The answer decides whether an unsupervised screen is worth building on. Labels are used ONLY to score the detectors on
validation rows; no detector ever sees isFraud when it is fitted, and no setting is tuned on the labels.

Detectors (fixed, label-free settings):
  iforest  sklearn IsolationForest, score = -score_samples
  kmeans   MiniBatchKMeans (k = --k), score = distance to the nearest centroid
  pca      PCA (--pcs components), score = squared reconstruction error: how far a row sits from the main directions
           of variation in the fit rows
  amount   naive benchmark: raw TransactionAmt as the score (shows the detectors are not just ranking by amount)
  ensemble the mean of the three detectors' percentile ranks within the validation slice (equal weights, no labels;
           the average of ranks puts the differently scaled scores on one scale)
  has_identity, n_missing   naive benchmarks: whether the row has an identity record, and how many base features are
           missing. Identity rows are rare (24%) and carry more fraud, so a detector can score well just by flagging
           them; these benchmarks, and the within-group AP below, check how much of the lift is that.
  random   expected AP of a random ranking = the validation fraud rate

Feature spaces for the detectors:
  base     the same common numeric features as ablation.py (honours --drop-groups), plus hour/dow
  hist     base + the k1_k5 card-history features
Each detector is also scored separately inside the rows with an identity record and inside the rows without
(AP_id, AP_noid; their random baselines are the fraud rates of those rows).
Preprocessing is fitted on the fit rows only: median imputation, quantile transform to a normal, clip at +/-5.

Usage:
  python3 -I unsupervised.py --transaction train_transaction.csv --identity train_identity.csv --out eda_out
  python3 -I unsupervised.py ... --drop-groups C D V --tag noCDV
  python3 -I unsupervised.py ... --quick        # smoke run: every 3rd fit row
Needs ablation.py in the same folder and eda_out/card_features.parquet + feature_sets.json from card_features.py.
"""
import argparse
import sys
import os
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.cluster import MiniBatchKMeans
from scipy.stats import rankdata
from sklearn.decomposition import PCA
from sklearn.metrics import average_precision_score
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import QuantileTransformer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # -I does not add the script folder
import ablation as ab


def build_space(df, base, sets, space):
    """Numeric matrix for the detectors (labels never touched). Returns float32 array and column names."""
    t = df["TransactionDT"].to_numpy()
    extra = pd.DataFrame({"hour": (t // 3600) % 24, "dow": (t // 86400) % 7})
    parts = [base.reset_index(drop=True), extra]
    if space == "hist":
        parts.append(df[sets["k1_k5"]].reset_index(drop=True))
    X = pd.concat(parts, axis=1)
    X = X.loc[:, ~X.columns.duplicated()]
    return X.to_numpy(np.float32), list(X.columns)


class Prep:
    """Median impute -> quantile-normal -> clip. Fitted on fit rows only."""

    def fit(self, X, seed):
        self.med = np.nanmedian(X, axis=0)
        self.med = np.where(np.isnan(self.med), 0.0, self.med)
        self.qt = QuantileTransformer(n_quantiles=200, output_distribution="normal", subsample=100_000,
                                      random_state=seed)
        self.qt.fit(self._imp(X))
        return self

    def _imp(self, X):
        return np.where(np.isnan(X), self.med, X)

    def transform(self, X):
        return np.clip(self.qt.transform(self._imp(X)), -5, 5).astype(np.float32)


def fit_detector(kind, Z, seed, n_jobs, k, pcs):
    if kind == "iforest":
        return IsolationForest(n_estimators=200, max_samples=256, random_state=seed, n_jobs=n_jobs).fit(Z)
    if kind == "pca":
        return PCA(n_components=pcs, svd_solver="randomized", random_state=seed).fit(Z)
    return MiniBatchKMeans(n_clusters=k, batch_size=4096, n_init=3, random_state=seed).fit(Z)


def score(kind, model, Z):
    if kind == "iforest":
        return -model.score_samples(Z)
    if kind == "pca":
        return ((Z - model.inverse_transform(model.transform(Z))) ** 2).sum(axis=1)
    return model.transform(Z).min(axis=1)


def sub_ap(yv, sv, mask):
    """AP inside a subset of the validation rows (nan if the subset has no fraud)."""
    return average_precision_score(yv[mask], sv[mask]) if mask.any() and yv[mask].sum() > 0 else np.nan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--transaction", required=True)
    ap.add_argument("--identity", required=True)
    ap.add_argument("--out", default="eda_out")
    ap.add_argument("--train-frac", type=float, default=0.7)
    ap.add_argument("--fit-frac", type=float, default=0.5)
    ap.add_argument("--folds", type=int, default=3)
    ap.add_argument("--spaces", nargs="+", default=["base", "hist"], choices=["base", "hist"])
    ap.add_argument("--k", type=int, default=20, help="K-means clusters (fixed, not tuned)")
    ap.add_argument("--pcs", type=int, default=30, help="PCA components (fixed, not tuned)")
    ap.add_argument("--n-jobs", type=int, default=-1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--drop-groups", nargs="*", default=[], choices=["C", "D", "V"])
    ap.add_argument("--tag", default="")
    ap.add_argument("--quick", action="store_true", help="every 3rd fit row (smoke run)")
    a = ap.parse_args()
    sfx = f"_{a.tag}" if a.tag else ""
    warnings.filterwarnings("ignore")

    df, base, cat_cols, sets, need = ab.load(a)
    y = df["isFraud"].to_numpy(int)
    dt = df["TransactionDT"].to_numpy()
    cutoff = np.quantile(dt, a.train_frac)
    dev = np.flatnonzero(dt <= cutoff)
    dd = dt[dev]
    bounds = np.quantile(dd, [a.fit_frac + (1 - a.fit_frac) * j / a.folds for j in range(a.folds + 1)])
    bounds[-1] = dd.max()
    print(f"rows {len(df):,}; development window {len(dev):,}; dropped groups: {a.drop_groups or 'none'}; "
          f"detector spaces {a.spaces}; k={a.k}; pcs={a.pcs}")
    spaces = {s: build_space(df, base, sets, s) for s in a.spaces}
    for s, (X, cols) in spaces.items():
        print(f"  space {s}: {X.shape[1]} features")

    kinds = ["iforest", "kmeans", "pca"]
    rows = []
    amt = df["TransactionAmt"].to_numpy(float)
    has_id = df["has_identity"].to_numpy(int)
    t0 = time.time()
    for j in range(a.folds):
        fit_pos = dev[dt[dev] <= bounds[j]]
        val_pos = dev[(dt[dev] > bounds[j]) & (dt[dev] <= bounds[j + 1])]
        if a.quick:
            fit_pos = fit_pos[::3]
        yv = y[val_pos]
        idv = has_id[val_pos] == 1
        rows.append({"fold": j, "space": "-", "detector": "random", **{k_: np.nan for k_ in ("AUC",)},
                     "AP": yv.mean(), "recall@1%": 0.01, "recall@5%": 0.05,
                     "AP_id": yv[idv].mean(), "AP_noid": yv[~idv].mean()})
        n_miss = {s_: np.isnan(X[val_pos]).sum(axis=1).astype(float) for s_, (X, _) in spaces.items()}
        bench = {"amount": np.nan_to_num(amt[val_pos]), "has_identity": idv.astype(float),
                 "n_missing": n_miss[next(iter(spaces))]}
        for bname, bs in bench.items():
            m = ab.metrics(yv, bs)
            rows.append({"fold": j, "space": "-", "detector": bname, "AP": m["AP"], "AUC": m["AUC"],
                         "recall@1%": m["recall@1%"], "recall@5%": m["recall@5%"],
                         "AP_id": sub_ap(yv, bs, idv), "AP_noid": sub_ap(yv, bs, ~idv)})
        for sname, (X, cols) in spaces.items():
            prep = Prep().fit(X[fit_pos], a.seed)
            Zf, Zv = prep.transform(X[fit_pos]), prep.transform(X[val_pos])
            ranks = []
            for kind in kinds:
                det = fit_detector(kind, Zf, a.seed, a.n_jobs, a.k, a.pcs)
                sv = score(kind, det, Zv)
                ranks.append(rankdata(sv) / len(sv))
                m = ab.metrics(yv, sv)
                rows.append({"fold": j, "space": sname, "detector": kind, "AP": m["AP"], "AUC": m["AUC"],
                             "recall@1%": m["recall@1%"], "recall@5%": m["recall@5%"],
                             "AP_id": sub_ap(yv, sv, idv), "AP_noid": sub_ap(yv, sv, ~idv)})
                print(f"fold {j} {sname:4s} {kind:8s} AP {m['AP']:.4f} (random {yv.mean():.4f}) AUC {m['AUC']:.4f} "
                      f"rec@5% {m['recall@5%']:.3f}   [{time.time() - t0:.0f}s]")
            ens = np.mean(ranks, axis=0)
            m = ab.metrics(yv, ens)
            rows.append({"fold": j, "space": sname, "detector": "ensemble", "AP": m["AP"], "AUC": m["AUC"],
                         "recall@1%": m["recall@1%"], "recall@5%": m["recall@5%"],
                         "AP_id": sub_ap(yv, ens, idv), "AP_noid": sub_ap(yv, ens, ~idv)})
            print(f"fold {j} {sname:4s} ensemble AP {m['AP']:.4f} AUC {m['AUC']:.4f} rec@5% {m['recall@5%']:.3f}")

    q1 = pd.DataFrame(rows)
    q1.round(5).to_csv(os.path.join(a.out, f"unsup_results{sfx}.csv"), index=False)
    s1 = q1.groupby(["space", "detector"])[["AP", "AUC", "recall@1%", "recall@5%", "AP_id", "AP_noid"]].mean()
    prev = q1[q1.detector == "random"]["AP"].mean()
    s1["AP_lift_vs_random"] = s1["AP"] / prev
    rnd = q1[q1.detector == "random"][["AP_id", "AP_noid"]].mean()
    s1["lift_id"], s1["lift_noid"] = s1["AP_id"] / rnd["AP_id"], s1["AP_noid"] / rnd["AP_noid"]
    s1.round(4).to_csv(os.path.join(a.out, f"unsup_summary{sfx}.csv"))
    print("\nUNSUPERVISED DETECTORS (mean over folds; random AP = validation fraud rate)")
    print(s1.round(4).to_string())

    print(f"\nwrote unsup_*{sfx}.csv to {a.out}/")


if __name__ == "__main__":
    main()
