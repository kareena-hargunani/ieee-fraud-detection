#!/usr/bin/env python3
"""Correlation EDA for the IEEE-CIS numeric columns (TransactionAmt, dist*, C*, D*, V*).

Training window only (earliest --train-frac of TransactionDT).

What it computes
  1. Rank correlation between every pair of columns over the training rows (Pearson correlation of ranks).
  2. Hierarchical clustering (average linkage) on 1 - |rho| -> one representative per cluster.
     The representative is chosen WITHOUT labels: fewest missing values, then the most central column
     (highest mean |rho| to the other members of its cluster), then column order.
     This script never reads isFraud.

Method notes
  * Each column is ranked once over all of its non-missing training rows (average ties), then correlated on
    pairwise-complete rows. Textbook Spearman re-ranks for every pair using only the rows both columns share;
    this is not identical but is much faster and close.
  * Pairs with fewer than --min-pairs complete rows are NaN and treated as "not similar" when clustering.
  * Correlation is association, not causation.

Usage
  python3 -I correlation_eda.py --transaction train_transaction.csv --out eda_out
  (add --max-rows 200000 for a faster run on a random sample of training rows)
"""
import argparse
import hashlib
import os
import re

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform

FAMILY_ORDER = {"TransactionAmt": 0, "dist": 1, "C": 2, "D": 3, "V": 4}


def family(c):
    if c == "TransactionAmt":
        return "Amt"
    if c.startswith("dist"):
        return "dist"
    return c[0]


def pick_columns(header):
    cols = [c for c in header
            if c in ("TransactionAmt", "dist1", "dist2") or re.fullmatch(r"[CDV]\d+", c)]

    def key(c):
        m = re.fullmatch(r"([A-Za-z]+)(\d*)", c)
        fam = "TransactionAmt" if c == "TransactionAmt" else m.group(1)
        return (FAMILY_ORDER.get(fam, 9), int(m.group(2)) if m.group(2) else 0)

    return sorted(cols, key=key)


def rank_frame(X):
    R = pd.DataFrame(index=X.index)
    for c in X.columns:
        R[c] = X[c].rank(method="average", na_option="keep").astype(np.float32)
    return R


def pair_counts(R):
    M = R.notna().to_numpy(dtype=np.float32)
    return pd.DataFrame(M.T @ M, index=R.columns, columns=R.columns)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--transaction", required=True)
    ap.add_argument("--out", default="eda_out")
    ap.add_argument("--train-frac", type=float, default=0.7)
    ap.add_argument("--min-pairs", type=int, default=1000)
    ap.add_argument("--cluster-thresh", type=float, default=0.9,
                    help="stop merging when the average |rho| between groups would fall below this (average linkage)")
    ap.add_argument("--pair-min", type=float, default=0.5,
                    help="list pairs with |rho| >= this in corr_pairs.csv")
    ap.add_argument("--max-rows", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    header = pd.read_csv(a.transaction, nrows=0).columns.tolist()
    cols = pick_columns(header)
    use = ["TransactionDT"] + cols
    dtypes = {c: np.float32 for c in cols}
    df = pd.read_csv(a.transaction, usecols=use, dtype=dtypes)
    cutoff = df["TransactionDT"].quantile(a.train_frac)
    df = df[df["TransactionDT"] <= cutoff].reset_index(drop=True)
    if a.max_rows and len(df) > a.max_rows:
        df = df.sample(a.max_rows, random_state=a.seed).reset_index(drop=True)
    print(f"training rows: {len(df):,}   numeric columns: {len(cols)}")

    R = rank_frame(df[cols])

    # column stats
    stats = pd.DataFrame({"column": cols})
    stats["family"] = [family(c) for c in cols]
    stats["pct_missing"] = [100 * df[c].isna().mean() for c in cols]
    stats["n_nonmissing"] = [int(df[c].notna().sum()) for c in cols]
    stats["n_unique"] = [int(df[c].nunique()) for c in cols]
    pat = {c: hashlib.md5(np.packbits(df[c].notna().to_numpy()).tobytes()).hexdigest()[:6] for c in cols}
    stats["missing_pattern_id"] = [pat[c] for c in cols]

    # pooled
    print("pooled correlation ...")
    n_pool = pair_counts(R)
    rho_pool = R.corr(method="pearson", min_periods=a.min_pairs)

    rho_pool.round(4).to_csv(os.path.join(a.out, "corr_pooled.csv"))

    # clustering on pooled |rho|
    D = 1 - rho_pool.abs().fillna(0).to_numpy(dtype=float)
    D = np.clip((D + D.T) / 2, 0, 1)
    np.fill_diagonal(D, 0)
    Z = linkage(squareform(D, checks=False), method="average")
    lab = fcluster(Z, t=1 - a.cluster_thresh, criterion="distance")
    stats["cluster"] = lab
    stats["cluster_size"] = stats.groupby("cluster")["column"].transform("size")
    # label-free representative: fewest missing, then most central in its cluster, then column order
    A = pd.DataFrame(1 - D, index=rho_pool.index, columns=rho_pool.columns)   # |rho|, NaN treated as 0
    centrality = {}
    for cl, members in stats.groupby("cluster")["column"]:
        members = list(members)
        for c in members:
            others = [m for m in members if m != c]
            centrality[c] = float(A.loc[c, others].mean()) if others else 1.0
    stats["centrality"] = stats["column"].map(centrality)
    stats["col_order"] = np.arange(len(stats))
    stats = stats.sort_values(["cluster", "pct_missing", "centrality", "col_order"],
                              ascending=[True, True, False, True])
    rep = stats.groupby("cluster")["column"].first()
    stats["is_representative"] = stats["column"].isin(rep.values)
    stats = stats.drop(columns="col_order")
    stats.to_csv(os.path.join(a.out, "corr_column_stats.csv"), index=False)

    # pair list
    iu = np.triu_indices(len(cols), k=1)
    P = pd.DataFrame({
        "a": np.array(cols)[iu[0]], "b": np.array(cols)[iu[1]],
        "n_pooled": n_pool.to_numpy()[iu].astype(int),
        "rho_pooled": rho_pool.to_numpy()[iu],
    })
    cl = dict(zip(stats["column"], stats["cluster"]))
    P["same_cluster"] = P["a"].map(cl) == P["b"].map(cl)
    P["same_missing_pattern"] = P["a"].map(pat) == P["b"].map(pat)
    P["family_pair"] = P["a"].map(family) + "-" + P["b"].map(family)
    P = P[P["rho_pooled"].abs() >= a.pair_min].copy()
    P["abs_pooled"] = P["rho_pooled"].abs()
    P = P.sort_values("abs_pooled", ascending=False).drop(columns="abs_pooled").round(4)
    P.to_csv(os.path.join(a.out, "corr_pairs.csv"), index=False)

    # summary
    lines = []
    lines.append(f"training rows {len(df):,}; columns {len(cols)}; clusters at average |rho|>={a.cluster_thresh}: "
                 f"{stats['cluster'].nunique()} (representatives kept: {int(stats['is_representative'].sum())})")
    lines.append("")
    lines.append("clusters by family (columns -> clusters):")
    for f, g in stats.groupby("family"):
        lines.append(f"  {f}: {len(g)} -> {g['cluster'].nunique()}")
    lines.append("")
    lines.append("distribution of |rho_pooled| over column pairs (all pairs with >= min-pairs rows):")
    allp = rho_pool.to_numpy()[iu]
    allp = np.abs(allp[~np.isnan(allp)])
    for t in (0.3, 0.5, 0.8, 0.9, 0.99):
        lines.append(f"  share >= {t}: {(allp >= t).mean():.1%}")
    lines.append(f"  pairs not estimable (< {a.min_pairs} complete rows): "
                 f"{np.isnan(rho_pool.to_numpy()[iu]).mean():.1%}")
    txt = "\n".join(lines)
    open(os.path.join(a.out, "corr_summary.txt"), "w").write(txt + "\n")
    print(txt)
    print(f"\nwrote files to {a.out}/: corr_pooled.csv, corr_pairs.csv, "
          f"corr_column_stats.csv, corr_summary.txt")


if __name__ == "__main__":
    main()
