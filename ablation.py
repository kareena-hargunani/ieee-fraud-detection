#!/usr/bin/env python3
"""Time-forward ablation: which entity key (if any) and which regime handling help a gradient-boosted model?

Pre-specified design (nothing here is tuned on the data):
  * Development window = oldest --train-frac (0.7) of TransactionDT. The newest 30% is NOT touched
    unless you run --final once, after choosing a configuration.
  * Folds are time-forward inside the development window: fit on everything up to boundary b_j minus
    --gap-days, validate on (b_j, b_{j+1}]. Boundaries are DT quantiles of the development window
    from --fit-frac (0.5) to 1.0 in --folds (3) equal steps.
  * Feature sets (from feature_sets.json written by card_features.py):
        none   time features + has_identity (+ pre_break depending on regime)
        k1     none + card1-key history features
        k5     none + (card1+card2..6+addr1)-key history features
        k1_k5  none + both
  * Regimes for weeks 0-3 (the pre-break period):
        all       fit on all weeks, no pre_break feature
        all_flag  fit on all weeks, pre_break included as a feature (always 0 in later windows)
        post      fit only on rows with pre_break == 0
  * Common features for every config: TransactionAmt, dist1/2, C*, D*, V representatives (from
    corr_column_stats.csv if present), id_01..id_11, resolution width/height, low-cardinality columns as
    ordinal codes, and the high-cardinality categorical columns (card2, card3, card5, addr1, addr2, the email
    domains, and the parsed device, OS and browser families) passed to LightGBM as native categoricals.
    card1 is not a feature. Levels are coded over all rows (no labels are used) and missing is its own level.
  * Model: LightGBM with fixed hyperparameters.
  * Metrics: average precision (primary), ROC-AUC, recall and precision at 1% and 5% alert rates.

Limitations: labels in the fit window are treated as known (no label delay) unless you set --gap-days;
V representatives were chosen without labels (see correlation_eda.py); ordinal codes are used for the
low-cardinality categoricals; 3 folds give a rough, not precise, uncertainty picture.

Usage
  python3 -I ablation.py --transaction train_transaction.csv --identity train_identity.csv --out eda_out
  options: --sets none k1 k5 k1_k5  --regimes all all_flag post  --folds 3  --gap-days 0  --quick
  after choosing:  --final --final-set none --final-regime all
  redundancy test: --drop-groups C D --regimes all --tag noCD   (also try --drop-groups C D V --tag noCDV)
"""
import argparse
import json
import os
import re
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

MISSING = "(missing)"
LAST = {}  # y and scores of the most recent run_config call (used by curves.py)
C_COLS = [f"C{i}" for i in range(1, 15)]
D_COLS = [f"D{i}" for i in range(1, 16)]
M_COLS = [f"M{i}" for i in range(1, 10)]
LOW_CARD = ["ProductCD", "card4", "card6", "DeviceType", "id_12", "id_15", "id_16", "id_23", "id_27", "id_28",
            "id_29", "id_34", "id_35", "id_36", "id_37", "id_38"] + M_COLS
ID_NUM = [f"id_{i:02d}" for i in range(1, 12)]
CAT_COLS = ["card2", "card3", "card5", "addr1", "addr2", "P_emaildomain", "R_emaildomain",
            "dev_family", "os_family", "browser_family"]


def _norm(v):
    s = pd.Series(v).astype(object)
    return s.where(s.notna(), MISSING).astype(str)


# ---------------------------------------------------------------- data
def parse_families(df):
    if "DeviceInfo" in df:
        s = df["DeviceInfo"].astype("object").where(df["DeviceInfo"].notna())
        df["dev_family"] = s.map(lambda x: re.split(r"[ /_\-]", str(x).lower())[0] if pd.notna(x) else np.nan)
    if "id_30" in df:
        df["os_family"] = df["id_30"].map(lambda x: re.match(r"[a-z ]*?(?=\s*[\d_.]|$)", str(x).lower()).group(0).strip()
                                          if pd.notna(x) else np.nan)
    if "id_31" in df:
        df["browser_family"] = df["id_31"].map(lambda x: re.sub(r"\s+", " ", re.sub(r"[\d.]+", "", str(x).lower())).strip()
                                               if pd.notna(x) else np.nan)
    if "id_33" in df:
        wh = df["id_33"].astype("object").map(lambda x: re.match(r"(\d+)x(\d+)", str(x)) if pd.notna(x) else None)
        df["res_w"] = wh.map(lambda m: float(m.group(1)) if m else np.nan)
        df["res_h"] = wh.map(lambda m: float(m.group(2)) if m else np.nan)
    return df


def load(a):
    th = set(pd.read_csv(a.transaction, nrows=0).columns)
    vcols = [f"V{i}" for i in range(1, 340) if f"V{i}" in th]
    stats_path = os.path.join(a.out, "corr_column_stats.csv")
    if os.path.exists(stats_path):
        st = pd.read_csv(stats_path)
        reps = set(st.loc[st["is_representative"], "column"])
        vcols = [c for c in vcols if c in reps]
    want = (["TransactionID", "TransactionDT", "isFraud", "TransactionAmt", "dist1", "dist2", "card2", "card3", "card5",
             "addr1", "addr2", "P_emaildomain", "R_emaildomain"] + C_COLS + D_COLS + vcols +
            [c for c in LOW_CARD if c not in ("DeviceType",) and not c.startswith("id_")])
    tx = pd.read_csv(a.transaction, usecols=[c for c in dict.fromkeys(want) if c in th])
    ih = set(pd.read_csv(a.identity, nrows=0).columns)
    icols = ["TransactionID"] + [c for c in ID_NUM + ["DeviceType", "DeviceInfo", "id_12", "id_15", "id_16", "id_23", "id_27",
                                                      "id_28", "id_29", "id_30", "id_31", "id_33", "id_34", "id_35",
                                                      "id_36", "id_37", "id_38"] if c in ih]
    df = tx.merge(pd.read_csv(a.identity, usecols=icols), on="TransactionID", how="left")
    df = parse_families(df)

    sets = json.load(open(os.path.join(a.out, "feature_sets.json")))
    feat_path = os.path.join(a.out, "card_features.parquet")
    feats = pd.read_parquet(feat_path) if os.path.exists(feat_path) else pd.read_csv(os.path.join(a.out, "card_features.csv.gz"))
    need = sorted({c for s in sets.values() for c in s})
    df = df.merge(feats[["TransactionID"] + need], on="TransactionID", how="left")
    df = df.sort_values(["TransactionDT", "TransactionID"]).reset_index(drop=True)

    drop = set()
    for g, cols_g in (("C", C_COLS), ("D", D_COLS), ("V", vcols)):
        if g in a.drop_groups:
            drop |= set(cols_g)
    num = [c for c in ["TransactionAmt", "dist1", "dist2"] + C_COLS + D_COLS + vcols + ID_NUM + ["res_w", "res_h"]
           if c in df and c not in drop]
    low = [c for c in LOW_CARD if c in df]
    codes = pd.DataFrame({c: pd.factorize(df[c])[0].astype(np.float32) for c in low})
    codes[codes < 0] = np.nan
    base = pd.concat([df[num].astype(np.float32), codes.add_suffix("_code")], axis=1)
    cat_cols = [c for c in CAT_COLS if c in df]
    return df, base, cat_cols, sets, need


# ---------------------------------------------------------------- model + metrics
def make_model(seed, n_jobs):
    try:
        import lightgbm as lgb
    except ImportError:
        raise SystemExit("lightgbm is required (pip install lightgbm): the categorical columns are passed to it as categoricals")
    return lgb.LGBMClassifier(n_estimators=500, learning_rate=0.05, num_leaves=63, min_child_samples=100,
                              subsample=0.8, subsample_freq=1, colsample_bytree=0.5, reg_lambda=1.0,
                              random_state=seed, n_jobs=n_jobs, verbose=-1), "lightgbm"


def metrics(y, p):
    out = {"AP": average_precision_score(y, p), "AUC": roc_auc_score(y, p)}
    order = np.argsort(-p, kind="stable")
    for q in (0.01, 0.05):
        top = order[:max(1, int(len(y) * q))]
        out[f"recall@{int(q * 100)}%"] = y[top].sum() / y.sum()
        out[f"precision@{int(q * 100)}%"] = y[top].mean()
    return out


def run_config(df, base, cat_cols, sets, name, regime, fit_pos, val_pos, y, a):
    cols = [c for c in sets[name] if not (c == "pre_break" and regime != "all_flag")]
    pre = df["pre_break"].to_numpy() if "pre_break" in df else np.zeros(len(df), int)
    if regime == "post":
        fit_pos = fit_pos[pre[fit_pos] == 0]
    # the high-cardinality columns go to LightGBM as integer-coded categoricals, appended last
    cc = df.attrs.setdefault("cat_codes", {})
    for c in cat_cols:
        if c not in cc:
            cc[c] = pd.factorize(_norm(df[c]))[0].astype(np.float32)
    Xf = [base.iloc[fit_pos].to_numpy(np.float32), df[cols].iloc[fit_pos].to_numpy(np.float32)]
    Xv = [base.iloc[val_pos].to_numpy(np.float32), df[cols].iloc[val_pos].to_numpy(np.float32)]
    if cat_cols:
        Xf.append(np.column_stack([cc[c][fit_pos] for c in cat_cols]))
        Xv.append(np.column_stack([cc[c][val_pos] for c in cat_cols]))
    Xf, Xv = np.hstack(Xf), np.hstack(Xv)
    feat_names = list(base.columns) + cols + [f"cat_{c}" for c in cat_cols]
    model, kind = make_model(a.seed, a.n_jobs)
    model.fit(Xf, y[fit_pos], categorical_feature=list(range(Xf.shape[1] - len(cat_cols), Xf.shape[1])))
    p = model.predict_proba(Xv)[:, 1]
    LAST["y"], LAST["p"] = y[val_pos], p
    return metrics(y[val_pos], p), model, feat_names, kind


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--transaction", required=True)
    ap.add_argument("--identity", required=True)
    ap.add_argument("--out", default="eda_out")
    ap.add_argument("--train-frac", type=float, default=0.7)
    ap.add_argument("--fit-frac", type=float, default=0.5)
    ap.add_argument("--folds", type=int, default=3)
    ap.add_argument("--gap-days", type=float, default=0.0)
    ap.add_argument("--sets", nargs="+", default=["none", "k1", "k5", "k1_k5"])
    ap.add_argument("--regimes", nargs="+", default=["all", "all_flag", "post"])
    ap.add_argument("--n-jobs", type=int, default=-1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--quick", action="store_true", help="fit on every 3rd fit row (fast smoke run)")
    ap.add_argument("--final", action="store_true")
    ap.add_argument("--final-set", default=None)
    ap.add_argument("--final-regime", default=None)
    ap.add_argument("--drop-groups", nargs="*", default=[], choices=["C", "D", "V"],
                    help="remove Vesta's engineered column groups from the common features (tests whether the card-history "
                         "sets were redundant with them)")
    ap.add_argument("--tag", default="", help="suffix for the output files, e.g. --tag noCD writes ablation_summary_noCD.csv")
    a = ap.parse_args()
    sfx = f"_{a.tag}" if a.tag else ""
    warnings.filterwarnings("ignore")
    df, base, cat_cols, sets, need = load(a)
    y = df["isFraud"].to_numpy(int)
    dt = df["TransactionDT"].to_numpy()
    cutoff = np.quantile(dt, a.train_frac)
    dev = np.flatnonzero(dt <= cutoff)
    gap = a.gap_days * 86400
    print(f"rows {len(df):,}; development window {len(dev):,} rows (DT <= {cutoff:,.0f}); categorical columns: {cat_cols}")
    print(f"dropped groups: {a.drop_groups or 'none'}")
    print(f"base features {base.shape[1]}; feature sets: { {k: len(v) for k, v in sets.items()} }")

    if a.final:
        assert a.final_set and a.final_regime, "--final needs --final-set and --final-regime"
        fit_pos = dev[dt[dev] <= cutoff - gap]
        val_pos = np.flatnonzero(dt > cutoff)
        m, model, names, kind = run_config(df, base, cat_cols, sets, a.final_set, a.final_regime, fit_pos, val_pos, y, a)
        print(f"FINAL ({kind}) set={a.final_set} regime={a.final_regime}: " + ", ".join(f"{k}={v:.4f}" for k, v in m.items()))
        pd.DataFrame([{"set": a.final_set, "regime": a.final_regime, "n_fit": len(fit_pos), "n_val": len(val_pos),
                       "val_fraud_rate": y[val_pos].mean(), **m}]).round(5).to_csv(os.path.join(a.out, f"final_results{sfx}.csv"), index=False)
        if hasattr(model, "feature_importances_"):
            imp = pd.Series(model.feature_importances_, index=names).sort_values(ascending=False)
            imp.head(40).to_csv(os.path.join(a.out, f"final_importance{sfx}.csv"), header=["importance"])
            print(imp.head(15).to_string())
        return

    dd = dt[dev]
    fr = [a.fit_frac + (1 - a.fit_frac) * j / a.folds for j in range(a.folds + 1)]
    bounds = np.quantile(dd, fr)
    bounds[-1] = dd.max()
    rows, path = [], os.path.join(a.out, f"ablation_results{sfx}.csv")
    t0 = time.time()
    for j in range(a.folds):
        fit_pos = dev[dt[dev] <= bounds[j] - gap]
        val_pos = dev[(dt[dev] > bounds[j]) & (dt[dev] <= bounds[j + 1])]
        if a.quick:
            fit_pos = fit_pos[::3]
        for regime in a.regimes:
            for name in a.sets:
                m, _, _, kind = run_config(df, base, cat_cols, sets, name, regime, fit_pos, val_pos, y, a)
                rows.append({"fold": j, "regime": regime, "set": name, "n_fit": len(fit_pos), "n_val": len(val_pos),
                             "val_fraud_rate": y[val_pos].mean(), **m})
                pd.DataFrame(rows).round(5).to_csv(path, index=False)
                print(f"[{(time.time() - t0) / 60:5.1f} min] fold {j} {regime:<8} {name:<7} AP={m['AP']:.4f} "
                      f"AUC={m['AUC']:.4f} recall@1%={m['recall@1%']:.3f}")
    res = pd.DataFrame(rows)
    keycols = ["regime", "set"]
    summ = res.groupby(keycols).agg(AP=("AP", "mean"), AP_min=("AP", "min"), AP_max=("AP", "max"), AUC=("AUC", "mean"),
                                    recall_1pct=("recall@1%", "mean"), recall_5pct=("recall@5%", "mean")).reset_index()
    piv = res.pivot_table(index=["fold", "regime"], columns="set", values="AP")
    if "none" in piv.columns and len(piv.columns) > 1:
        d = piv.sub(piv["none"], axis=0).drop(columns="none").reset_index().melt(id_vars=["fold", "regime"],
                                                                               var_name="set", value_name="dAP")
        dm = d.groupby(keycols)["dAP"].agg(["mean", "min", "max"]).reset_index()
        dm.columns = keycols + ["dAP_vs_none_mean", "dAP_vs_none_min", "dAP_vs_none_max"]
        summ = summ.merge(dm, on=keycols, how="left")
    if "all" in a.regimes and "none" in a.sets:
        bc = res[(res.regime == "all") & (res.set == "none")].set_index("fold")["AP"].to_dict()
        r2 = res.assign(d=[r.AP - bc.get(r.fold, np.nan) for r in res.itertuples()])
        summ = summ.merge(r2.groupby(keycols)["d"].mean().rename("dAP_vs_none_all").reset_index(), on=keycols, how="left")
    summ.round(4).to_csv(os.path.join(a.out, f"ablation_summary{sfx}.csv"), index=False)
    print("\nSUMMARY (mean over folds; dAP columns are paired by fold)")
    print(summ.round(4).to_string(index=False))
    print(f"\nmodel: {kind}; wrote ablation_results{sfx}.csv and ablation_summary{sfx}.csv to {a.out}/")
    print("Pre-specified rule: prefer a configuration only if its dAP is positive in every fold; otherwise treat as no clear gain.")


if __name__ == "__main__":
    main()
