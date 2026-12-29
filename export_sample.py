#!/usr/bin/env python3
"""Export the first N rows of train_transaction.csv, joined to train_identity.csv.

Usage:
    python3 -I export_sample.py --transaction train_transaction.csv --identity train_identity.csv --n 100 --out sample

Writes <out>_wide.csv (one row per transaction) and <out>_by_column.csv
(one row per column, one column per transaction: easier to read with 434 fields).
"""
import argparse
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--transaction", required=True)
ap.add_argument("--identity")
ap.add_argument("--n", type=int, default=100)
ap.add_argument("--out", default="sample")
a = ap.parse_args()

tx = pd.read_csv(a.transaction, nrows=a.n)  # first n rows in file order
df = tx
if a.identity:
    ident = pd.read_csv(a.identity)
    df = tx.merge(ident, on="TransactionID", how="left", validate="one_to_one")
df.to_csv(f"{a.out}_wide.csv", index=False)
t = df.set_index("TransactionID").T
t.index.name = "column"
t.to_csv(f"{a.out}_by_column.csv")
print(f"{len(df)} rows x {df.shape[1]} columns; identity matched for "
      f"{df['id_01'].notna().sum() if 'id_01' in df else 0} rows")
