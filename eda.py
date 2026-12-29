#!/usr/bin/env python3
"""EDA for the IEEE-CIS fraud data (train_transaction.csv + optional train_identity.csv).

Usage:
    python3 -I eda.py --transaction PATH --identity PATH --out OUTDIR

Outputs (CSV unless noted) in OUTDIR:
    level_profile.txt         row grain, identity coverage, time span, candidate entity keys
    column_summary.csv        dtype, inferred kind, % missing (overall and first vs last third of time),
                              top-value share, fraud rate when missing / present
    time_profile.csv          rows, identity coverage and fraud rate per week
    numeric_stats.csv         count, mean, median, Q1, Q3, min, max
    value_shares.csv          % of rows per value for boolean and categorical columns
    missing_groups.csv        columns whose missingness pattern is identical across rows
    missing_implications.csv  "when A is missing, B is (almost) always missing" between groups
"""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

ID_COL = "TransactionID"
TARGET = "isFraud"
# Numeric codes that are categorical by meaning (not quantities)
CODED_CATEGORICAL = {"card1", "card2", "card3", "card5", "addr1", "addr2"}
MAX_CATS_SHOWN = 15
IMPLICATION_THRESHOLD = 0.99
# Skip implications whose consequent is missing in nearly every row (trivially true)
TRIVIAL_BASE_RATE = 0.95
ENTITY_KEY_CANDIDATES = {
    "card1": ["card1"],
    "card1+card2": ["card1", "card2"],
    "card1-3+card5": ["card1", "card2", "card3", "card5"],
    "card1-3+card5+addr1": ["card1", "card2", "card3", "card5", "addr1"],
}


def load(transaction_path, identity_path):
    tx = pd.read_csv(transaction_path)
    id_cols = []
    has_identity = pd.Series(False, index=tx.index)
    n_identity_rows = 0
    if identity_path:
        ident = pd.read_csv(identity_path)
        n_identity_rows = len(ident)
        id_cols = [c for c in ident.columns if c != ID_COL]
        dup = ident[ID_COL].duplicated().sum()
        if dup:
            print(f"WARNING: identity table has {dup} duplicate {ID_COL}s; keeping first")
            ident = ident.drop_duplicates(ID_COL)
        df = tx.merge(ident, on=ID_COL, how="left", validate="one_to_one")
        has_identity = df[ID_COL].isin(ident[ID_COL])
    else:
        df = tx
    # halve memory on the wide float block
    f64 = df.select_dtypes("float64").columns
    df[f64] = df[f64].astype("float32")
    return df, id_cols, has_identity, n_identity_rows, len(tx)


def infer_kind(s, name):
    if name == ID_COL:
        return "id"
    if s.dtype == bool:
        return "boolean"
    if not pd.api.types.is_numeric_dtype(s):
        vals = set(s.dropna().unique())
        if vals and (vals <= {"T", "F"} or vals <= {"True", "False"}):
            return "boolean"
        return "categorical"
    if name in CODED_CATEGORICAL:
        return "categorical"
    vals = set(s.dropna().unique()) if s.nunique(dropna=True) <= 2 else None
    if vals is not None and vals <= {0, 1}:
        return "boolean"
    return "numeric"


def level_profile(df, id_cols, has_identity, n_identity_rows, n_tx_rows, out):
    lines = []
    add = lines.append
    add("== Data level ==")
    add(f"rows after merge: {len(df):,}   columns: {df.shape[1]}")
    uniq = df[ID_COL].nunique()
    add(f"{ID_COL}: {uniq:,} unique of {len(df):,} rows -> "
        + ("one row per transaction (transaction-level data)" if uniq == len(df)
           else "NOT unique; rows are not purely transaction-level"))
    if id_cols:
        add(f"identity table rows: {n_identity_rows:,} "
            f"({n_identity_rows / n_tx_rows:.1%} of transactions have an identity record); "
            f"{len(id_cols)} identity columns")
    if TARGET in df:
        add(f"overall fraud rate ({TARGET}=1): {df[TARGET].mean():.4%}")
    if "TransactionDT" in df:
        add(f"TransactionDT span: {df['TransactionDT'].min():,.0f} to {df['TransactionDT'].max():,.0f} "
            f"seconds from an unknown reference = {(df['TransactionDT'].max() - df['TransactionDT'].min()) / 86400:.0f} days")
    add("")
    add("== Candidate entity (customer proxy) keys ==")
    add("No customer ID exists. Each key below is a guess at 'same cardholder'; "
        "NaN is treated as its own value.")
    for label, cols in ENTITY_KEY_CANDIDATES.items():
        if not all(c in df for c in cols):
            continue
        sizes = df.groupby(cols, dropna=False).size()
        q = sizes.quantile([0.5, 0.9]).to_dict()
        in_big = sizes[sizes >= 5].sum() / len(df)
        add(f"{label:22s} entities={len(sizes):>9,}  txns/entity median={q[0.5]:.0f} p90={q[0.9]:.0f} "
            f"max={sizes.max():,}  single-txn entities={(sizes == 1).mean():.1%}  "
            f"rows in entities with >=5 txns={in_big:.1%}")
    text = "\n".join(lines)
    (out / "level_profile.txt").write_text(text + "\n")
    print(text)


def column_summary(df, id_cols, has_identity, kinds):
    miss = df.isna()
    rows = []
    y = df[TARGET] if TARGET in df else None
    early = late = None
    if "TransactionDT" in df:
        lo, hi = df["TransactionDT"].quantile([1 / 3, 2 / 3])
        early, late = (df["TransactionDT"] <= lo).to_numpy(), (df["TransactionDT"] > hi).to_numpy()
    for c in df.columns:
        m = miss[c]
        nonmiss = df[c].dropna()
        top_share = nonmiss.value_counts(normalize=True).iloc[0] * 100 if len(nonmiss) else np.nan
        r = {"column": c, "dtype": str(df[c].dtype), "kind": kinds[c],
             "n_missing": int(m.sum()), "pct_missing": m.mean() * 100,
             "n_unique": int(nonmiss.nunique()),
             "top_value_pct_of_nonmissing": top_share}
        if early is not None:
            r["pct_missing_first_third"] = m.to_numpy()[early].mean() * 100
            r["pct_missing_last_third"] = m.to_numpy()[late].mean() * 100
        if c in id_cols:
            r["pct_missing_if_identity_row_exists"] = m[has_identity].mean() * 100 if has_identity.any() else np.nan
        if y is not None and c != TARGET and 0 < m.sum() < len(m):
            r["fraud_rate_if_missing"] = y[m].mean() * 100
            r["fraud_rate_if_present"] = y[~m].mean() * 100
        rows.append(r)
    return pd.DataFrame(rows), miss


def time_profile(df, has_identity):
    if "TransactionDT" not in df:
        return pd.DataFrame()
    week = (df["TransactionDT"] // (86400 * 7)).astype(int).rename("week")
    g = pd.DataFrame({"week": week, "has_identity": has_identity.to_numpy()})
    if TARGET in df:
        g[TARGET] = df[TARGET].to_numpy()
    agg = g.groupby("week").agg(n_rows=("week", "size"), pct_has_identity=("has_identity", "mean"),
                                **({"fraud_rate_pct": (TARGET, "mean")} if TARGET in df else {}))
    agg["pct_has_identity"] *= 100
    if "fraud_rate_pct" in agg:
        agg["fraud_rate_pct"] *= 100
    return agg.reset_index()


def numeric_stats(df, kinds):
    cols = [c for c in df.columns if kinds[c] == "numeric"]
    d = df[cols].describe(percentiles=[0.25, 0.5, 0.75]).T
    d = d.rename(columns={"25%": "q1", "50%": "median", "75%": "q3"})
    return d[["count", "mean", "median", "q1", "q3", "min", "max"]].rename_axis("column").reset_index()


def value_shares(df, kinds):
    out = []
    n = len(df)
    for c in df.columns:
        if kinds[c] not in ("boolean", "categorical"):
            continue
        vc = df[c].value_counts(dropna=False)
        n_missing = int(df[c].isna().sum())
        vc = vc[vc.index.notna()]
        shown = vc.head(MAX_CATS_SHOWN)
        for val, cnt in shown.items():
            out.append({"column": c, "kind": kinds[c], "value": val, "n": int(cnt),
                        "pct_of_rows": cnt / n * 100,
                        "pct_of_nonmissing": cnt / (n - n_missing) * 100 if n > n_missing else np.nan})
        rest = vc.iloc[MAX_CATS_SHOWN:]
        if len(rest):
            out.append({"column": c, "kind": kinds[c], "value": f"(other: {len(rest)} values)",
                        "n": int(rest.sum()), "pct_of_rows": rest.sum() / n * 100,
                        "pct_of_nonmissing": rest.sum() / (n - n_missing) * 100})
        if n_missing:
            out.append({"column": c, "kind": kinds[c], "value": "(missing)", "n": n_missing,
                        "pct_of_rows": n_missing / n * 100, "pct_of_nonmissing": np.nan})
    return pd.DataFrame(out)


def missing_structure(miss, cols_with_missing):
    """Group columns with identical missingness patterns; find group-level implications."""
    sig = {}
    for c in cols_with_missing:
        h = hashlib.md5(np.packbits(miss[c].to_numpy()).tobytes()).hexdigest()
        sig.setdefault(h, []).append(c)
    groups = list(sig.values())
    n = len(miss)
    gdf = pd.DataFrame({
        "group_id": range(len(groups)),
        "n_columns": [len(g) for g in groups],
        "pct_missing": [miss[g[0]].mean() * 100 for g in groups],
        "columns": [", ".join(g) for g in groups],
    }).sort_values(["n_columns", "pct_missing"], ascending=False)

    reps = [g[0] for g in groups]
    X_all = miss[reps].to_numpy()
    k = len(reps)
    C = np.zeros((k, k), dtype=np.float64)
    for i in range(0, n, 100_000):
        X = X_all[i:i + 100_000].astype(np.float32)
        C += X.T @ X
    base = np.diag(C) / n
    rows = []
    for a in range(k):
        for b in range(k):
            if a == b or C[a, a] == 0:
                continue
            p = C[a, b] / C[a, a]
            if p >= IMPLICATION_THRESHOLD and base[b] < TRIVIAL_BASE_RATE:
                rows.append({
                    "if_missing_group": a, "then_missing_group": b,
                    "p_B_missing_given_A_missing": p,
                    "p_A_missing_given_B_missing": C[a, b] / C[b, b],
                    "base_rate_B_missing": base[b],
                    "A_columns": ", ".join(groups[a][:6]) + (" ..." if len(groups[a]) > 6 else ""),
                    "B_columns": ", ".join(groups[b][:6]) + (" ..." if len(groups[b]) > 6 else ""),
                })
    idf = pd.DataFrame(rows)
    if len(idf):
        idf = idf.sort_values("p_B_missing_given_A_missing", ascending=False)
    return gdf, idf


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--transaction", required=True)
    ap.add_argument("--identity")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    df, id_cols, has_identity, n_ident, n_tx = load(args.transaction, args.identity)
    level_profile(df, id_cols, has_identity, n_ident, n_tx, out)

    kinds = {c: infer_kind(df[c], c) for c in df.columns}
    summary, miss = column_summary(df, id_cols, has_identity, kinds)
    summary.to_csv(out / "column_summary.csv", index=False)
    time_profile(df, has_identity).to_csv(out / "time_profile.csv", index=False)
    numeric_stats(df, kinds).to_csv(out / "numeric_stats.csv", index=False)
    value_shares(df, kinds).to_csv(out / "value_shares.csv", index=False)

    cols_with_missing = [c for c in df.columns if 0 < miss[c].sum() < len(df)]
    groups, impl = missing_structure(miss, cols_with_missing)
    groups.to_csv(out / "missing_groups.csv", index=False)
    impl.to_csv(out / "missing_implications.csv", index=False)

    print("\n== Column kinds ==")
    print(summary["kind"].value_counts().to_string())
    print(f"\ncolumns with any missing: {len(cols_with_missing)} of {df.shape[1]}; "
          f"fully missing: {int((summary.pct_missing == 100).sum())}")
    print(f"missingness groups (identical patterns): {len(groups)}; "
          f"implications found: {len(impl)}")
    print(f"\nwrote outputs to {out}")


if __name__ == "__main__":
    main()
