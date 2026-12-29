#!/usr/bin/env python3
"""Fraud-rate diagnostic by category, computed on the TRAINING WINDOW ONLY.

Per column it writes:
  catdiag_<col>.csv         per-category n, fraud, rate, Wilson 95% CI, lift, first-/second-half rates
  threshold_sweep_<col>.csv how many categories / rows / fraud survive different "rare" cutoffs
and across all columns:
  column_ranking.csv        one row per column: levels, coverage, IV, stability (use this to compare features)

Usage:
    python3 -I category_diagnostic.py --transaction train_transaction.csv --identity train_identity.csv --preset all --out eda_out
    python3 -I category_diagnostic.py --transaction train_transaction.csv --columns card5 addr1 --verbose

--train-frac is a placeholder until the train/validation split is fixed: the training window is
the earliest FRAC of the TransactionDT range.

IV (information value) is a credit-scoring screening statistic. Levels with fewer than --min-fraud
fraud events are pooled into "(other)" first, which limits the upward bias IV has for many-level
columns. iv_present drops missing rows (and, for identity columns, rows with no identity record)
entirely, so it measures signal beyond missingness.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

Z = 1.959964  # 95%
CATEGORICAL = ["ProductCD", "card2", "card3", "card4", "card5", "card6",
               "P_emaildomain", "R_emaildomain", "M4", "id_12", "id_15", "id_16", "id_23", "id_27",
               "id_28", "id_29", "id_30", "id_31", "id_33", "id_34", "DeviceType", "DeviceInfo"]
BOOLEAN = ["M1", "M2", "M3", "M5", "M6", "M7", "M8", "M9", "id_35", "id_36", "id_37", "id_38"]
MISSING = "(missing)"
NO_ID = "(no identity record)"  # identity columns: transaction has no row in train_identity
SPECIAL = {MISSING, NO_ID}


def wilson(k, n, z=Z):
    k, n = np.asarray(k, float), np.asarray(n, float)
    p = k / n
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return centre - half, centre + half


def as_label(s):
    """Stable string labels; integral floats print as ints; NaN -> '(missing)'."""
    if pd.api.types.is_float_dtype(s):
        return s.map(lambda v: MISSING if pd.isna(v) else (str(int(v)) if float(v).is_integer() else str(v)))
    return s.astype(object).where(s.notna(), MISSING).astype(str)


def diagnose(df, col, global_rate, mid_dt, no_ident=None):
    lab = as_label(df[col])
    if no_ident is not None:
        lab = lab.mask(no_ident.to_numpy(), NO_ID)
    g = pd.DataFrame({"cat": lab, "y": df["isFraud"].to_numpy(),
                      "h2": (df["TransactionDT"] > mid_dt).to_numpy()})
    t = g.groupby("cat").agg(n=("y", "size"), n_fraud=("y", "sum"))
    t["fraud_rate_pct"] = t.n_fraud / t.n * 100
    lo, hi = wilson(t.n_fraud, t.n)
    t["ci_low_pct"], t["ci_high_pct"] = lo * 100, hi * 100
    t["lift_vs_overall"] = t.fraud_rate_pct / (global_rate * 100)
    for name, mask in (("h1", ~g.h2), ("h2", g.h2)):
        s = g[mask].groupby("cat").agg(n=("y", "size"), f=("y", "sum"))
        t[f"n_{name}"] = s.n.reindex(t.index).fillna(0).astype(int)
        t[f"fraud_{name}"] = s.f.reindex(t.index).fillna(0).astype(int)
        t[f"fraud_rate_{name}_pct"] = (t[f"fraud_{name}"] / t[f"n_{name}"].where(t[f"n_{name}"] > 0) * 100)
    t["pct_of_rows"] = t.n / t.n.sum() * 100
    t["pct_of_fraud"] = t.n_fraud / t.n_fraud.sum() * 100
    return t.sort_values("n", ascending=False).reset_index()


def sweep(t):
    rows = []
    for crit, vals in (("min_fraud_events", [5, 10, 20, 40, 100]), ("min_rows", [100, 500, 1000, 5000])):
        col = "n_fraud" if crit == "min_fraud_events" else "n"
        for v in vals:
            keep = t[col] >= v
            rows.append({"criterion": crit, "threshold": v, "categories_total": len(t),
                         "categories_kept": int(keep.sum()), "categories_grouped": int((~keep).sum()),
                         "pct_rows_kept": t.loc[keep, "n"].sum() / t.n.sum() * 100,
                         "pct_fraud_kept": t.loc[keep, "n_fraud"].sum() / t.n_fraud.sum() * 100})
    return pd.DataFrame(rows)


def iv(n, f):
    """Information value over buckets; +0.5 smoothing guards against empty cells."""
    n, f = np.asarray(n, float), np.asarray(f, float)
    ev, ne = f + 0.5, (n - f) + 0.5
    d_ev, d_ne = ev / ev.sum(), ne / ne.sum()
    return float(((d_ne - d_ev) * np.log(d_ne / d_ev)).sum())


def summarize(col, t, min_fraud):
    special = t.cat.isin(SPECIAL)
    kept = (t.n_fraud >= min_fraud) & ~special
    bucket = np.where(kept | special, t.cat, "(other)")
    b = t.assign(bucket=bucket).groupby("bucket")[["n", "n_fraud", "n_h1", "fraud_h1", "n_h2", "fraud_h2"]].sum()
    present = b.drop(index=[x for x in SPECIAL if x in b.index])
    k = t[kept]
    stab = k[(k.n_h1 >= 30) & (k.n_h2 >= 30)]
    spearman = (stab.fraud_rate_h1_pct.corr(stab.fraud_rate_h2_pct, method="spearman")
                if len(stab) >= 5 else np.nan)
    top = k.sort_values("lift_vs_overall", ascending=False).head(1)
    miss = t[t.cat == MISSING]
    noid = t[t.cat == NO_ID]
    return {
        "column": col,
        "n_levels": int((~special).sum()),
        "pct_no_identity_record": float(noid.pct_of_rows.iloc[0]) if len(noid) else 0.0,
        "pct_missing": float(miss.pct_of_rows.iloc[0]) if len(miss) else 0.0,
        "levels_kept": int(kept.sum()),
        "pct_rows_in_kept_levels": float(k.n.sum() / t.n.sum() * 100),
        "min_lift_kept": float(k.lift_vs_overall.min()) if len(k) else np.nan,
        "max_lift_kept": float(k.lift_vs_overall.max()) if len(k) else np.nan,
        "top_lift_level": top.cat.iloc[0] if len(top) else "",
        "iv_all": iv(b.n, b.n_fraud),
        "iv_present": iv(present.n, present.n_fraud) if len(present) > 1 else np.nan,
        "iv_h1": iv(b.n_h1, b.fraud_h1),
        "iv_h2": iv(b.n_h2, b.fraud_h2),
        "spearman_h1_h2": spearman,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--transaction", required=True)
    ap.add_argument("--identity", help="train_identity.csv; needed for the id_* / DeviceType / DeviceInfo columns")
    ap.add_argument("--columns", nargs="+")
    ap.add_argument("--preset", choices=["all"], help="all = the categorical + boolean columns found in the EDA")
    ap.add_argument("--train-frac", type=float, default=0.7)
    ap.add_argument("--min-fraud", type=int, default=40, help="min fraud events for a level to stand alone")
    ap.add_argument("--out", default="eda_out")
    ap.add_argument("--verbose", action="store_true", help="also print each column's table and sweep")
    a = ap.parse_args()
    cols = (CATEGORICAL + BOOLEAN) if a.preset == "all" else (a.columns or ["card5"])
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    h_tx = set(pd.read_csv(a.transaction, nrows=0).columns)
    h_id = set(pd.read_csv(a.identity, nrows=0).columns) - {"TransactionID"} if a.identity else set()
    cols_tx = [c for c in cols if c in h_tx]
    cols_id = [c for c in cols if c in h_id and c not in h_tx]
    skipped = [c for c in cols if c not in h_tx and c not in h_id]
    if skipped:
        hint = " (pass --identity for id_*/Device columns)" if not a.identity else ""
        print(f"skipping columns not found: {skipped}{hint}")
    cols = cols_tx + cols_id
    df = pd.read_csv(a.transaction, usecols=["TransactionID", "TransactionDT", "isFraud"] + cols_tx)
    has_identity = pd.Series(True, index=df.index)
    if cols_id:
        ident = pd.read_csv(a.identity, usecols=["TransactionID"] + cols_id)
        has_identity = df.TransactionID.isin(ident.TransactionID)
        df = df.merge(ident.drop_duplicates("TransactionID"), on="TransactionID", how="left", validate="one_to_one")
    lo, hi = df.TransactionDT.min(), df.TransactionDT.max()
    cutoff = lo + a.train_frac * (hi - lo)
    tr = df[df.TransactionDT <= cutoff]
    tr_noid = ~has_identity.loc[tr.index]
    mid = lo + (cutoff - lo) / 2
    g = tr.isFraud.mean()
    print(f"training window: TransactionDT <= {cutoff:,.0f} ({a.train_frac:.0%} of the range); "
          f"{len(tr):,} of {len(df):,} rows; fraud rate {g:.3%}; first/second half split at {mid:,.0f}\n")
    pd.set_option("display.width", 220, "display.max_columns", 30)
    rows = []
    for col in cols:
        t = diagnose(tr, col, g, mid, tr_noid if col in cols_id else None)
        t.to_csv(out / f"catdiag_{col}.csv", index=False)
        s = sweep(t)
        s.to_csv(out / f"threshold_sweep_{col}.csv", index=False)
        rows.append(summarize(col, t, a.min_fraud))
        if a.verbose:
            print(f"=== {col}: {len(t)} distinct values (incl. missing) ===")
            print(t.head(20)[["cat", "n", "n_fraud", "fraud_rate_pct", "ci_low_pct", "ci_high_pct",
                              "lift_vs_overall", "fraud_rate_h1_pct", "fraud_rate_h2_pct"]].round(2).to_string(index=False))
            print(s.round(1).to_string(index=False))
            print()
    rank = pd.DataFrame(rows).sort_values("iv_present", ascending=False)
    rank.to_csv(out / "column_ranking.csv", index=False)
    print(f"column ranking (levels with <{a.min_fraud} fraud events pooled into '(other)'; sorted by iv_present):")
    print(rank.round(3).to_string(index=False))
    print(f"\nwrote per-column tables and column_ranking.csv to {out}")


if __name__ == "__main__":
    main()
