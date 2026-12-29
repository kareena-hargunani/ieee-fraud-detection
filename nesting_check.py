#!/usr/bin/env python3
"""How much of each column is determined by card1?  (card1 ~ the card identifier we use for history features)

For every column X it reports, over rows where X is present and card1 groups with >= --min-group rows:
  pct_groups_single_valued  share of card1 groups in which X takes exactly one value
  modal_agreement           share of rows whose X equals their card1 group's most common X value
  modal_agreement_chance    same statistic after randomly shuffling X across rows (what chance gives)
  theil_u                   (H(X) - H(X | card1)) / H(X): share of X's uncertainty removed by knowing card1
  theil_u_chance            same after shuffling X (small groups inflate U even with no relationship)
  u_excess                  theil_u - theil_u_chance  (the number to compare across columns)
No label (isFraud) is used, so there is no leakage concern and all rows are used.

Usage:
    python3 -I nesting_check.py --transaction train_transaction.csv --identity train_identity.csv --out eda_out
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

KEY = "card1"
COLUMNS = ["card2", "card3", "card4", "card5", "card6", "addr1", "addr2", "P_emaildomain", "R_emaildomain",
           "ProductCD", "M1", "M2", "M3", "M4", "M5", "M6", "M7", "M8", "M9",
           "id_12", "id_15", "id_16", "id_23", "id_27", "id_28", "id_29", "id_30", "id_31", "id_33", "id_34",
           "id_35", "id_36", "id_37", "id_38", "DeviceType", "DeviceInfo"]


def stats(g, x):
    """g, x: aligned 1-D arrays (no missing). Returns single-valued share, modal agreement, Theil's U."""
    d = pd.DataFrame({"g": g, "x": x})
    c = d.groupby(["g", "x"], sort=False).size().rename("c").reset_index()
    ng = c.groupby("g")["c"].transform("sum")
    N = c["c"].sum()
    single = (c.groupby("g")["x"].transform("size") == 1)
    single_share = single.groupby(c["g"]).first().mean()
    modal = c.groupby("g")["c"].max().sum() / N
    nx = c.groupby("x")["c"].sum()
    h_x = -(nx / N * np.log(nx / N)).sum()
    h_cond = -((c["c"] / N) * np.log(c["c"] / ng)).sum()
    u = (h_x - h_cond) / h_x if h_x > 0 else np.nan
    return single_share, modal, u


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--transaction", required=True)
    ap.add_argument("--identity")
    ap.add_argument("--min-group", type=int, default=5)
    ap.add_argument("--perms", type=int, default=3, help="shuffles averaged for the chance baseline")
    ap.add_argument("--out", default="eda_out")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    h_tx = set(pd.read_csv(a.transaction, nrows=0).columns)
    h_id = set(pd.read_csv(a.identity, nrows=0).columns) - {"TransactionID"} if a.identity else set()
    cols_tx = [c for c in COLUMNS if c in h_tx]
    cols_id = [c for c in COLUMNS if c in h_id and c not in h_tx]
    skipped = [c for c in COLUMNS if c not in h_tx and c not in h_id]
    if skipped:
        print(f"skipping columns not found: {skipped}" + ("" if a.identity else " (pass --identity for id_*/Device columns)"))
    df = pd.read_csv(a.transaction, usecols=["TransactionID", KEY] + cols_tx)
    if cols_id:
        ident = pd.read_csv(a.identity, usecols=["TransactionID"] + cols_id).drop_duplicates("TransactionID")
        df = df.merge(ident, on="TransactionID", how="left", validate="one_to_one")
    rng = np.random.default_rng(0)
    rows = []
    for col in cols_tx + cols_id:
        sub = df[[KEY, col]].dropna()
        size = sub.groupby(KEY)[KEY].transform("size")
        sub = sub[size >= a.min_group]
        if len(sub) == 0 or sub[col].nunique() < 2:
            continue
        g, x = sub[KEY].to_numpy(), sub[col].to_numpy()
        single, modal, u = stats(g, x)
        perm = [stats(g, rng.permutation(x)) for _ in range(a.perms)]
        rows.append({
            "column": col,
            "rows_used": len(sub),
            "pct_of_all_rows": len(sub) / len(df) * 100,
            "card1_groups": sub[KEY].nunique(),
            "distinct_values": sub[col].nunique(),
            "pct_groups_single_valued": single * 100,
            "modal_agreement_pct": modal * 100,
            "modal_agreement_chance_pct": np.mean([p[1] for p in perm]) * 100,
            "theil_u": u,
            "theil_u_chance": np.mean([p[2] for p in perm]),
            "u_excess": u - np.mean([p[2] for p in perm]),
        })
    res = pd.DataFrame(rows).sort_values("u_excess", ascending=False)
    res.to_csv(out / "nesting_vs_card1.csv", index=False)
    pd.set_option("display.width", 250, "display.max_columns", 30)
    print(f"nesting vs {KEY} (card1 groups with >= {a.min_group} rows where the column is present), sorted by u_excess:")
    print(res.round(3).to_string(index=False))
    print(f"\nwrote {out / 'nesting_vs_card1.csv'}")


if __name__ == "__main__":
    main()
