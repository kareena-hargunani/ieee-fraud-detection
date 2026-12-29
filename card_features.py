#!/usr/bin/env python3
"""Entity-history and time features for the IEEE-CIS fraud project (v2: key is a parameter).

No unique card/holder ID exists. Two candidate group keys are built side by side so the
choice can be made by out-of-time validation (see feature_sets.json):
    k1   card1
    k5  card1 + card2..card6 + addr1      (missing values are their own level)
Every history feature uses ONLY strictly earlier rows of the same key (ordered by
TransactionDT, ties broken by TransactionID). No labels are used anywhere.

Per-key features (prefix k1_ / k5_)
    secs_since_prev            seconds since the key's previous row (NaN if none)
    n_prior_1h/_24h/_7d/_30d   earlier rows of the key in the trailing window
    logamt_z                   z-score of log1p(amount) vs the key's earlier amounts (NaN until --min-hist rows)
    logamt_minus_prior_max     log1p(amount) minus the max earlier log1p(amount)
    <col>_seen_before / _share_prior / _same_as_prev
                               for P_emaildomain, ProductCD, DeviceInfo, id_31 (and addr1 for k1 only,
                               since addr1 is part of k5)
    n_prior_cum                cumulative earlier rows. SAVED BUT EXCLUDED from every feature set: it only
                               grows with time, so validation values fall outside the training range.
Key-free features: hour, dow, hour_sin, hour_cos, pre_break (week < --break-week), has_identity.
(start_day = TransactionDT/86400 - D1 is intentionally NOT built: it failed the stability test.)

Outputs (in --out): card_features.parquet (or .csv.gz), card_feature_report.csv, feature_sets.json
    feature_sets.json maps set name -> columns:  none, k1, k5, k1_k5
    Use these for the ablation: same model, same time-forward validation, different sets.

Caveats: keys are group-level, not verified cardholders (a few hundred card1 groups hold about half the
rows). History is left-censored at the first row of the data.
Usage: python3 -I card_features.py --transaction train_transaction.csv --identity train_identity.csv --out eda_out --check-leak
"""
import argparse
import json
import os

import numpy as np
import pandas as pd

WINDOWS = {"1h": 3600, "24h": 86400, "7d": 7 * 86400, "30d": 30 * 86400}
KEYS = {
    "k1": ["card1"],
    "k5": ["card1", "card2", "card3", "card4", "card5", "card6", "addr1"],
}
NOVELTY = ["addr1", "P_emaildomain", "ProductCD", "DeviceInfo", "id_31"]


def load(tx_path, id_path):
    header = pd.read_csv(tx_path, nrows=0).columns
    want = ["TransactionID", "TransactionDT", "isFraud", "TransactionAmt", "ProductCD", "P_emaildomain",
            "card1", "card2", "card3", "card4", "card5", "card6", "addr1"]
    tx = pd.read_csv(tx_path, usecols=[c for c in want if c in header])
    tx["has_identity"] = False
    if id_path:
        ih = pd.read_csv(id_path, nrows=0).columns
        icols = ["TransactionID"] + [c for c in ("DeviceInfo", "id_31") if c in ih]
        ident = pd.read_csv(id_path, usecols=icols)
        tx = tx.merge(ident, on="TransactionID", how="left")
        tx["has_identity"] = tx["TransactionID"].isin(ident["TransactionID"])
    return tx


def key_features(df, keycols, prefix, novelty, min_hist):
    """df: any order. Returns DataFrame indexed by TransactionID."""
    keycols = [c for c in keycols if c in df]
    lab = df.groupby(keycols, dropna=False, sort=False).ngroup().to_numpy()
    order = np.lexsort((df["TransactionID"].to_numpy(), df["TransactionDT"].to_numpy(), lab))
    d = df.iloc[order].reset_index(drop=True)
    k = pd.Series(lab[order], name="_k")
    t = d["TransactionDT"].to_numpy(np.int64)
    g = d.groupby(k, sort=False)
    out = pd.DataFrame({"TransactionID": d["TransactionID"]})
    P = prefix + "_"

    out[P + "n_prior_cum"] = g.cumcount().to_numpy()
    out[P + "secs_since_prev"] = (d["TransactionDT"] - d.groupby(k)["TransactionDT"].shift(1)).to_numpy()

    codes = k.to_numpy(np.int64)  # ascending along rows: d is sorted by key then time
    big = int(t.max()) + 2 * max(WINDOWS.values()) + 1
    kk = codes * big + t
    idx = np.arange(len(d))
    for name, w in WINDOWS.items():
        lo = np.searchsorted(kk, kk - w, side="left")
        out[P + f"n_prior_{name}"] = idx - lo

    la = np.log1p(d["TransactionAmt"].clip(lower=0))
    cs = la.groupby(k).cumsum() - la
    cs2 = (la ** 2).groupby(k).cumsum() - la ** 2
    n = out[P + "n_prior_cum"].to_numpy().astype(float)
    with np.errstate(divide="ignore", invalid="ignore"):
        mean = cs / n
        var = np.maximum(cs2 / n - mean ** 2, 0)
        z = (la - mean) / np.sqrt(var)
    out[P + "logamt_z"] = np.where((n >= min_hist) & (var > 1e-12), z, np.nan)
    out[P + "logamt_minus_prior_max"] = (la - la.groupby(k).cummax().groupby(k).shift(1)).to_numpy()

    for c in novelty:
        if c not in d or c in keycols:
            continue
        valid = d[c].notna()
        v = valid.astype(int)
        obs_prior = (v.groupby(k).cumsum() - v).to_numpy()
        vcode = pd.factorize(d[c])[0].astype(np.int64)
        pair = np.where(vcode >= 0, codes * (vcode.max() + 2) + vcode, -1)
        pair_cum = pd.Series(pair).groupby(pair).cumcount().to_numpy()
        has_hist = valid.to_numpy() & (obs_prior > 0)
        out[P + f"{c}_seen_before"] = np.where(has_hist, (pair_cum > 0).astype(float), np.nan)
        with np.errstate(divide="ignore", invalid="ignore"):
            out[P + f"{c}_share_prior"] = np.where(has_hist, pair_cum / obs_prior, np.nan)
        ff = d.groupby(k, sort=False)[c].ffill()
        prev_val = ff.groupby(k).shift(1)
        same = (d[c] == prev_val).astype(float)
        out[P + f"{c}_same_as_prev"] = np.where(valid.to_numpy() & prev_val.notna().to_numpy(), same, np.nan)
    return out.set_index("TransactionID")


def time_features(df, break_week):
    t = df["TransactionDT"].to_numpy(np.int64)
    hour = (t // 3600) % 24
    return pd.DataFrame({
        "hour": hour, "dow": (t // 86400) % 7,
        "hour_sin": np.sin(2 * np.pi * hour / 24), "hour_cos": np.cos(2 * np.pi * hour / 24),
        "pre_break": ((t // (7 * 86400)) < break_week).astype(int),
        "has_identity": df["has_identity"].astype(int).to_numpy(),
    }, index=df["TransactionID"].to_numpy())


def build_all(df, min_hist=5, break_week=4):
    parts = [time_features(df, break_week)]
    for prefix, cols in KEYS.items():
        parts.append(key_features(df, cols, prefix, NOVELTY, min_hist))
    out = pd.concat(parts, axis=1)
    out.index.name = "TransactionID"
    return out.sort_index().reset_index()


def feature_sets(cols):
    base = ["hour", "dow", "hour_sin", "hour_cos", "pre_break", "has_identity"]
    k = {p: [c for c in cols if c.startswith(p + "_") and not c.endswith("n_prior_cum")] for p in KEYS}
    return {"none": base, "k1": base + k["k1"], "k5": base + k["k5"], "k1_k5": base + k["k1"] + k["k5"]}


def leak_check(df, **kw):
    full = build_all(df, **kw)
    cut = df["TransactionDT"].quantile(0.8)
    part = build_all(df[df["TransactionDT"] <= cut], **kw).reset_index(drop=True)
    f = full[full["TransactionID"].isin(part["TransactionID"])].reset_index(drop=True)
    return [c for c in part.columns if not np.allclose(f[c].to_numpy(float), part[c].to_numpy(float),
                                                       equal_nan=True, rtol=1e-9, atol=1e-9)], len(part)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--transaction", required=True)
    ap.add_argument("--identity", default=None)
    ap.add_argument("--out", default="eda_out")
    ap.add_argument("--train-frac", type=float, default=0.7)
    ap.add_argument("--min-hist", type=int, default=5)
    ap.add_argument("--break-week", type=int, default=4)
    ap.add_argument("--check-leak", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    tx = load(a.transaction, a.identity)
    print(f"rows {len(tx):,}")
    kw = dict(min_hist=a.min_hist, break_week=a.break_week)
    feats = build_all(tx, **kw)
    if a.check_leak:
        bad, n_early = leak_check(tx, **kw)
        print(f"leak check: rows in first 80% of time = {n_early:,}; features that changed when later rows were "
              f"removed: {bad if bad else 'none'}")

    meta = tx[["TransactionID", "TransactionDT", "isFraud"]].merge(feats, on="TransactionID")
    cutoff = meta["TransactionDT"].quantile(a.train_frac)
    tr, va = meta[meta.TransactionDT <= cutoff], meta[meta.TransactionDT > cutoff]
    rows = []
    for c in feats.columns[1:]:
        m = tr[c].notna()
        rows.append({"feature": c, "pct_nan_train": 100 * tr[c].isna().mean(), "pct_nan_val": 100 * va[c].isna().mean(),
                     "median_train": tr[c].median(), "median_val": va[c].median(),
                     "spearman_with_fraud_train": tr.loc[m, c].rank().corr(tr.loc[m, "isFraud"]) if m.sum() > 100 else np.nan,
                     "in_a_feature_set": c in {x for s in feature_sets(list(feats.columns)).values() for x in s}})
    rep = pd.DataFrame(rows)
    rep.round(4).to_csv(os.path.join(a.out, "card_feature_report.csv"), index=False)
    print(rep.round(3).to_string(index=False))

    sets = feature_sets(list(feats.columns))
    json.dump(sets, open(os.path.join(a.out, "feature_sets.json"), "w"), indent=1)
    print({k: len(v) for k, v in sets.items()})
    path = os.path.join(a.out, "card_features.parquet")
    try:
        feats.to_parquet(path, index=False)
    except Exception as e:  # noqa: BLE001
        path = os.path.join(a.out, "card_features.csv.gz")
        feats.to_csv(path, index=False)
        print(f"(parquet unavailable: {e}; wrote csv.gz)")
    print(f"\nwrote {path} ({len(feats):,} rows x {feats.shape[1] - 1} columns), card_feature_report.csv, feature_sets.json")
    print("spearman_with_fraud_train uses train-window labels only; it is descriptive, not a selection step")


if __name__ == "__main__":
    main()
