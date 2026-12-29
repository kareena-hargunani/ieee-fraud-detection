#!/usr/bin/env python3
"""Entity-key comparison for the IEEE-CIS fraud project (no labels used anywhere).

Question: card1 is too coarse to be one cardholder (a few hundred groups hold ~half the rows).
Which refinement, if any, gives a more defensible card/holder key?

PART A - D1 test. Is start_day = TransactionDT/86400 - D1 a stable per-card attribute?
  Reference groups = card1 groups with --ref-min..--ref-max rows (assumed to be mostly one
  holder; this is an assumption). Reported for reference groups and for giant groups (>= --giant):
    * share of rows within +/- --tol days of the group's median start_day, vs a shuffled baseline
    * giant groups: number of distinct integer start days needed to cover 80% of a group's rows
    * alternative meanings of D1: agreement with the days since the card's previous transaction
      in the data ("gap") and since its first transaction in the data ("age"); share of D1 == 0
      on the card's first row in the data vs other rows.

PART B - key ladder, each rung ADDS to the previous one (missing values are their own level):
    K1  card1
    K2  card1 + card2..card6
    K3  K2 + start_day bucket     (conditional on Part A; skip it if the D1 test fails)
    K4  K3 + addr1
    K5 K2 + addr1                (fallback if the start-day rung is dropped)
  For each key: number of keys, row-weighted key size, rows in keys >= --giant, singleton-key
  share (false-split signal), and validation-window coverage (share of validation rows with
  >=1 / >=5 earlier rows on the key, and whose key appears in the train window).
  Held-out purity: for attributes NOT in the key (P_emaildomain, id_31, DeviceInfo, addr1,
  start_day bucket), is the modal-value share inside child keys higher than if each parent
  key were split at random into children of the SAME sizes? Positive excess = the refinement
  separates coherent groups; ~0 = it only chops groups up.

Outputs (in --out): key_d1_test.csv, key_compare.csv, key_purity.csv, key_summary.txt
Usage: python3 -I key_compare.py --transaction train_transaction.csv --identity train_identity.csv --out eda_out
"""
import argparse
import os

import numpy as np
import pandas as pd


def load(tx_path, id_path):
    header = pd.read_csv(tx_path, nrows=0).columns
    want = ["TransactionID", "TransactionDT", "card1", "card2", "card3", "card4", "card5", "card6",
            "addr1", "D1", "P_emaildomain"]
    tx = pd.read_csv(tx_path, usecols=[c for c in want if c in header])
    if id_path:
        ih = pd.read_csv(id_path, nrows=0).columns
        icols = ["TransactionID"] + [c for c in ("id_31", "DeviceInfo") if c in ih]
        tx = tx.merge(pd.read_csv(id_path, usecols=icols), on="TransactionID", how="left")
    return tx.sort_values(["TransactionDT", "TransactionID"]).reset_index(drop=True)


def share_within(df, col, tol):
    med = df.groupby("card1")[col].transform("median")
    return ((df[col] - med).abs() <= tol).mean()


def d1_test(df, a):
    rows = []
    if "D1" not in df:
        return pd.DataFrame(), ["D1 not in file; Part A skipped"]
    d = df[df["D1"].notna()].copy()
    d["start"] = d["TransactionDT"] / 86400.0 - d["D1"]
    d["size"] = d.groupby("card1")["card1"].transform("size")
    total_sd = float(d["start"].std())
    if a.d1_diagnostics:
        d["gap"] = d.groupby("card1")["TransactionDT"].diff() / 86400.0
        d["age"] = (d["TransactionDT"] - d.groupby("card1")["TransactionDT"].transform("min")) / 86400.0
        d["is_first"] = d.groupby("card1").cumcount() == 0
    rng = np.random.default_rng(a.seed)
    lines = []
    for name, mask in [(f"reference {a.ref_min}-{a.ref_max} rows", (d["size"] >= a.ref_min) & (d["size"] <= a.ref_max)),
                       (f"giant >= {a.giant} rows", d["size"] >= a.giant)]:
        s = d[mask]
        if len(s) < 100:
            continue
        obs = share_within(s, "start", a.tol)
        base = []
        for _ in range(a.perms):
            t = s.copy()
            t["start"] = rng.permutation(t["start"].to_numpy())
            base.append(share_within(t, "start", a.tol))
        gm = s.groupby("card1")["start"].transform("mean")
        within_sd = float(np.sqrt(((s["start"] - gm) ** 2).mean()))
        r = {"group_type": name, "n_groups": s.card1.nunique(), "n_rows": len(s),
             "within_group_sd_days": within_sd, "total_sd_days_all_rows": total_sd,
             "within_to_total_sd_ratio": within_sd / total_sd,
             f"share_start_within_{a.tol:g}d_of_group_median": obs,
             "shuffled_baseline": float(np.mean(base))}
        if name.startswith("giant"):
            modes = []
            for _, g in s.groupby("card1"):
                vc = np.round(g["start"]).value_counts(normalize=True).cumsum()
                modes.append(int((vc < 0.8).sum() + 1))
            r["median_distinct_start_days_covering_80pct"] = float(np.median(modes))
        if a.d1_diagnostics:
            has_gap = s["gap"].notna()
            r["share_D1_within_tol_of_gap_since_prev_txn"] = float(((s.loc[has_gap, "D1"] - s.loc[has_gap, "gap"]).abs() <= a.tol).mean()) if has_gap.any() else np.nan
            r["spearman_D1_vs_gap"] = float(s.loc[has_gap, "D1"].corr(s.loc[has_gap, "gap"], method="spearman")) if has_gap.sum() > 30 else np.nan
            r["share_D1_within_tol_of_age_in_data"] = float(((s["D1"] - s["age"]).abs() <= a.tol).mean())
            r["spearman_D1_vs_age"] = float(s["D1"].corr(s["age"], method="spearman"))
            r["share_D1_eq_0_on_first_row"] = float((s.loc[s.is_first, "D1"] == 0).mean())
            r["share_D1_eq_0_on_later_rows"] = float((s.loc[~s.is_first, "D1"] == 0).mean())
        rows.append(r)
        lines.append(f"  {name}: {r['n_groups']:,} groups / {r['n_rows']:,} rows")
        lines.append(f"    within-group SD of start_day: {within_sd:.1f} days vs {total_sd:.1f} days across all rows "
                     f"(ratio {within_sd / total_sd:.2f}); within +/-{a.tol:g}d of group median: {obs:.1%} "
                     f"(shuffled {np.mean(base):.1%})")
        if "median_distinct_start_days_covering_80pct" in r:
            lines.append(f"    median distinct start days covering 80% of a group's rows = "
                         f"{r['median_distinct_start_days_covering_80pct']:.0f}")
        if a.d1_diagnostics:
            lines.append(f"    D1 vs gap-since-previous-txn: within tol {r['share_D1_within_tol_of_gap_since_prev_txn']:.1%}, "
                         f"spearman {r['spearman_D1_vs_gap']:.2f}; D1 vs age-in-data: within tol "
                         f"{r['share_D1_within_tol_of_age_in_data']:.1%}, spearman {r['spearman_D1_vs_age']:.2f}")
            lines.append(f"    D1 == 0 on the card's first row in data: {r['share_D1_eq_0_on_first_row']:.1%}; on later rows: "
                         f"{r['share_D1_eq_0_on_later_rows']:.1%}")
    return pd.DataFrame(rows), lines


def make_keys(df, a):
    k = {}
    card_attrs = [c for c in ["card2", "card3", "card4", "card5", "card6"] if c in df]
    k["K1 card1"] = ["card1"]
    k["K2 +card2-6"] = ["card1"] + card_attrs
    if "D1" in df:
        df["_start_bucket"] = np.round((df["TransactionDT"] / 86400.0 - df["D1"]) / a.sd_bin)
        k["K3 +start_day"] = k["K2 +card2-6"] + ["_start_bucket"]
    if "addr1" in df:
        if "K3 +start_day" in k:
            k["K4 +addr1"] = k["K3 +start_day"] + ["addr1"]
        k["K5 K2+addr1"] = k["K2 +card2-6"] + ["addr1"]
    return k


def ngroup(df, cols):
    return df.groupby(cols, dropna=False, sort=False).ngroup().to_numpy()


def modal_share(labels, values, min_rows):
    """Row-weighted share of rows equal to their group's modal value (rows with non-missing value,
    groups with >= min_rows such rows)."""
    m = ~pd.isna(values)
    t = pd.DataFrame({"g": labels[m], "v": pd.factorize(values[m])[0]})
    n = t.groupby("g").size()
    keep = n[n >= min_rows].index
    t = t[t["g"].isin(keep)]
    if len(t) == 0:
        return np.nan, 0
    top = t.groupby(["g", "v"]).size().groupby("g").max()
    return float(top.sum() / len(t)), int(len(t))


def random_children(parent, child, rng):
    """Labels from splitting each parent group at random into children with the same sizes."""
    n = len(parent)
    order = np.lexsort((rng.random(n), parent))          # rows sorted by parent, random within
    sizes = pd.DataFrame({"p": parent, "c": child}).groupby(["p", "c"], sort=True).size().reset_index(name="n")
    sizes = sizes.sort_values(["p", "c"], kind="stable")
    lab_sorted = np.repeat(np.arange(len(sizes)), sizes["n"].to_numpy())
    out = np.empty(n, dtype=np.int64)
    out[order] = lab_sorted
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--transaction", required=True)
    ap.add_argument("--identity", default=None)
    ap.add_argument("--out", default="eda_out")
    ap.add_argument("--train-frac", type=float, default=0.7)
    ap.add_argument("--ref-min", type=int, default=5)
    ap.add_argument("--ref-max", type=int, default=30)
    ap.add_argument("--giant", type=int, default=500)
    ap.add_argument("--tol", type=float, default=1.0, help="days")
    ap.add_argument("--sd-bin", type=float, default=1.0, help="start-day bucket width in days")
    ap.add_argument("--min-purity-rows", type=int, default=3)
    ap.add_argument("--perms", type=int, default=3)
    ap.add_argument("--d1-diagnostics", action="store_true",
                    help="also test whether D1 looks like days since the previous / first transaction")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rng = np.random.default_rng(a.seed)

    df = load(a.transaction, a.identity)
    cutoff = df["TransactionDT"].quantile(a.train_frac)
    df["is_train"] = df["TransactionDT"] <= cutoff
    lines = [f"rows {len(df):,}; train window DT <= {cutoff:,.0f}"]

    # Part A
    lines += ["", "PART A: is start_day = TransactionDT/86400 - D1 a stable per-card attribute?"]
    d1, l = d1_test(df, a)
    lines += l
    d1.round(4).to_csv(os.path.join(a.out, "key_d1_test.csv"), index=False)

    # Part B
    keys = make_keys(df, a)
    lines += ["", "PART B: key ladder (missing values are their own level)"]
    held = [c for c in ["P_emaildomain", "id_31", "DeviceInfo", "addr1", "_start_bucket"] if c in df]
    rows, prow = [], []
    labels = {}
    for name, cols in keys.items():
        lab = ngroup(df, cols)
        labels[name] = lab
        size = pd.Series(lab).map(pd.Series(lab).value_counts()).to_numpy()
        tmp = pd.DataFrame({"k": lab, "is_train": df["is_train"].to_numpy()})
        tmp["prior"] = tmp.groupby("k").cumcount()
        train_keys = set(tmp.loc[tmp.is_train, "k"])
        v = tmp[~tmp.is_train]
        rows.append({
            "key": name, "n_keys": int(len(np.unique(lab))),
            "median_key_size_row_weighted": float(np.median(size)),
            "pct_rows_in_keys_ge_giant": 100 * float((size >= a.giant).mean()),
            "pct_rows_in_singleton_keys": 100 * float((size == 1).mean()),
            "pct_keys_singleton": 100 * float((pd.Series(lab).value_counts() == 1).mean()),
            "val_pct_key_seen_in_train": 100 * float(v["k"].isin(train_keys).mean()),
            "val_pct_ge1_prior": 100 * float((v["prior"] >= 1).mean()),
            "val_pct_ge5_prior": 100 * float((v["prior"] >= 5).mean()),
        })
    comp = pd.DataFrame(rows)
    comp.round(2).to_csv(os.path.join(a.out, "key_compare.csv"), index=False)
    lines.append(comp.round(1).to_string(index=False))

    parent_of = {"K2 +card2-6": "K1 card1", "K3 +start_day": "K2 +card2-6", "K4 +addr1": "K3 +start_day",
                 "K5 K2+addr1": "K2 +card2-6"}
    in_key = {"K1 card1": set(), "K2 +card2-6": set(), "K3 +start_day": {"_start_bucket"},
              "K4 +addr1": {"_start_bucket", "addr1"}, "K5 K2+addr1": {"addr1"}}
    lines += ["", "held-out purity: modal-value share inside child keys vs the same parent split at random "
                  f"(children with >= {a.min_purity_rows} non-missing values)"]
    for name, par in parent_of.items():
        if name not in labels:
            continue
        for attr in held:
            if attr in in_key[name] or attr in in_key[par]:
                continue
            vals = df[attr].to_numpy()
            obs, n_used = modal_share(labels[name], vals, a.min_purity_rows)
            rnd = [modal_share(random_children(labels[par], labels[name], rng), vals, a.min_purity_rows)[0]
                   for _ in range(a.perms)]
            par_obs, _ = modal_share(labels[par], vals, a.min_purity_rows)
            prow.append({"key": name, "parent": par, "held_out_attribute": attr.replace("_start_bucket", "start_day"),
                         "rows_used": n_used, "modal_share_parent": par_obs, "modal_share_actual": obs,
                         "modal_share_random_split": float(np.mean(rnd)), "excess_over_random": obs - float(np.mean(rnd))})
    pur = pd.DataFrame(prow)
    pur.round(4).to_csv(os.path.join(a.out, "key_purity.csv"), index=False)
    if len(pur):
        lines.append(pur.round(3).to_string(index=False))
    lines += ["", "Reading guide: refinements are supported when excess_over_random is clearly > 0 for attributes not used "
                  "to build the key AND the key does not create many singleton keys or lose validation coverage."]
    txt = "\n".join(lines)
    open(os.path.join(a.out, "key_summary.txt"), "w").write(txt + "\n")
    print(txt)
    print(f"\nwrote key_d1_test.csv, key_compare.csv, key_purity.csv, key_summary.txt to {a.out}/")


if __name__ == "__main__":
    main()
