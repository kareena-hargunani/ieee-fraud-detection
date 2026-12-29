#!/usr/bin/env python3
"""Hyperparameter search for the fraud model, scored by average precision (PR-AUC) on the ablation's time-forward folds.

Purpose: how much PR-AUC does tuning add over the default model, and which parameters get it?

Steps
  1  baseline   default parameters, set --set, on every fold (same code path as the search, so gains are like-for-like)
  2  stage 1    --n-configs random parameter sets, each fitted on ONE fold (--screen-fold, default the middle one)
  3  stage 2    the --top best of stage 1 plus the default, fitted on ALL folds; winner = best mean AP
  4  rule       the winner replaces the default only if its dAP vs default is positive in every fold
  5  re-test     the winner is run with --also-sets (e.g. k1 k1_k5) to see whether history features help once tuned
  6  --final     one held-out run with the chosen parameters (run once; the search itself never touches the holdout)

Nothing here uses the holdout (newest 30% of time). Dev-fold AP of the winner is optimistically biased (best of many);
the held-out number is the honest one.

Usage
  python3 -I tune.py --transaction train_transaction.csv --identity train_identity.csv --out eda_out
  python3 -I tune.py ... --n-configs 24 --top 5 --also-sets k1 k1_k5
  python3 -I tune.py ... --final            # after the search; reads eda_out/tune_best.json
  python3 -I tune.py ... --replay           # re-scores the saved config on the dev folds (no search, no held-out data)
  options: --set none  --regime all  --drop-groups C D V  --tag NAME  --quick (every 3rd fit row, 4 configs, for a smoke run)
Needs ablation.py in the same folder and eda_out/card_features.parquet + feature_sets.json from card_features.py.
"""
import argparse
import sys
import json
import os
import time
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # -I does not add the script folder
import ablation as ab

try:
    import lightgbm as lgb
except ImportError:
    raise SystemExit("lightgbm is required (pip install lightgbm)")
KIND = "lightgbm"

DEFAULT_LGB = dict(n_estimators=500, learning_rate=0.05, num_leaves=63, min_child_samples=100, subsample=0.8,
                   colsample_bytree=0.5, reg_lambda=1.0)

SPACE_LGB = dict(n_estimators=[300, 600, 1000], learning_rate=[0.02, 0.03, 0.05, 0.08], num_leaves=[15, 31, 63, 127, 255],
                 min_child_samples=[20, 50, 100, 200, 400], subsample=[0.6, 0.8, 1.0], colsample_bytree=[0.3, 0.5, 0.7, 0.9],
                 reg_lambda=[0.0, 1.0, 5.0, 20.0])


def default_params():
    return dict(DEFAULT_LGB)


def space():
    return SPACE_LGB


def sample_configs(n, seed):
    rng = np.random.default_rng(seed)
    sp, seen, out = space(), set(), []
    while len(out) < n:
        c = {k: v[int(rng.integers(len(v)))] for k, v in sp.items()}
        key = tuple(sorted(c.items()))
        if key in seen or c == default_params():
            continue
        seen.add(key)
        out.append(c)
    return out


def build(params, seed, n_jobs):
    return lgb.LGBMClassifier(**dict(params), subsample_freq=1, random_state=seed, n_jobs=n_jobs, verbose=-1)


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
    ap.add_argument("--also-sets", nargs="*", default=[])
    ap.add_argument("--n-configs", type=int, default=24)
    ap.add_argument("--top", type=int, default=5)
    ap.add_argument("--screen-fold", type=int, default=None)
    ap.add_argument("--n-jobs", type=int, default=-1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--drop-groups", nargs="*", default=[], choices=["C", "D", "V"])
    ap.add_argument("--tag", default="")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--final", action="store_true")
    ap.add_argument("--replay", action="store_true",
                    help="score the config in tune_best.json on every dev fold and write replay_tuned.csv (a reproduction check)")
    a = ap.parse_args()
    sfx = f"_{a.tag}" if a.tag else ""
    warnings.filterwarnings("ignore")
    if a.quick:
        a.n_configs, a.top = min(a.n_configs, 4), min(a.top, 2)

    df, base, cat_cols, sets, need = ab.load(a)
    y = df["isFraud"].to_numpy(int)
    dt = df["TransactionDT"].to_numpy()
    cutoff = np.quantile(dt, a.train_frac)
    dev = np.flatnonzero(dt <= cutoff)
    best_path = os.path.join(a.out, f"tune_best{sfx}.json")
    current = {"params": None}
    ab.make_model = lambda seed, n_jobs: (build(current["params"], seed, n_jobs), KIND)
    print(f"model: {KIND}; rows {len(df):,}; dev {len(dev):,}; set {a.set}; regime {a.regime}; dropped {a.drop_groups or 'none'}")

    if a.final:
        info = json.load(open(best_path))
        current["params"] = info["params"]
        fit_pos, val_pos = dev, np.flatnonzero(dt > cutoff)
        for name in [info["set"]]:
            m, model, names, _ = ab.run_config(df, base, cat_cols, sets, name, info["regime"], fit_pos, val_pos, y, a)
            print(f"FINAL ({KIND}) set={name} regime={info['regime']} params={info['params']}")
            print(", ".join(f"{k}={v:.4f}" for k, v in m.items()))
            pd.DataFrame([{"set": name, "regime": info["regime"], "n_fit": len(fit_pos), "n_val": len(val_pos),
                           "val_fraud_rate": y[val_pos].mean(), "model": KIND, **info["params"], **m}]).round(5).to_csv(
                os.path.join(a.out, f"final_tuned{sfx}.csv"), index=False)
        return

    dd = dt[dev]
    fr = [a.fit_frac + (1 - a.fit_frac) * j / a.folds for j in range(a.folds + 1)]
    bounds = np.quantile(dd, fr)
    bounds[-1] = dd.max()
    folds = []
    for j in range(a.folds):
        fp = dev[dt[dev] <= bounds[j]]
        vp = dev[(dt[dev] > bounds[j]) & (dt[dev] <= bounds[j + 1])]
        folds.append((fp[::3] if a.quick else fp, vp))
    screen = a.screen_fold if a.screen_fold is not None else a.folds // 2
    t0 = time.time()

    def run(params, name, j):
        current["params"] = params
        fp, vp = folds[j]
        m, _, _, _ = ab.run_config(df, base, cat_cols, sets, name, a.regime, fp, vp, y, a)
        return m

    if a.replay:
        info = json.load(open(best_path))
        rows = []
        for j in range(a.folds):
            m = run(info["params"], info["set"], j)
            rows.append({"fold": j, "set": info["set"], "regime": info["regime"], **m})
            print(f"fold {j}: " + ", ".join(f"{k}={v:.4f}" for k, v in m.items()))
        pd.DataFrame(rows).round(5).to_csv(os.path.join(a.out, f"replay_tuned{sfx}.csv"), index=False)
        print(f"mean AP {np.mean([r['AP'] for r in rows]):.4f}; wrote replay_tuned{sfx}.csv")
        return

    # 1 baseline + 2 stage 1
    d = default_params()
    base_m = run(d, a.set, screen)
    print(f"stage 1 baseline (default) fold {screen}: AP {base_m['AP']:.4f}   [{time.time() - t0:.0f}s]")
    s1 = [{"id": "default", **d, "AP": base_m["AP"], "AUC": base_m["AUC"]}]
    for i, c in enumerate(sample_configs(a.n_configs, a.seed)):
        m = run(c, a.set, screen)
        s1.append({"id": f"c{i}", **c, "AP": m["AP"], "AUC": m["AUC"]})
        print(f"  c{i:02d} AP {m['AP']:.4f}  {c}   [{time.time() - t0:.0f}s]")
        pd.DataFrame(s1).round(5).to_csv(os.path.join(a.out, f"tune_stage1{sfx}.csv"), index=False)
    s1df = pd.DataFrame(s1)
    top_ids = list(s1df[s1df.id != "default"].sort_values("AP", ascending=False).head(a.top).id)
    cfg = {r["id"]: {k: r[k] for k in d} for r in s1}
    for r in cfg.values():
        for k, v in list(r.items()):
            r[k] = v.item() if hasattr(v, "item") else v

    # 3 stage 2
    cand = ["default"] + top_ids
    res = {}
    for cid in cand:
        res[cid] = [run(cfg[cid], a.set, j) for j in range(a.folds)]
        print(f"stage 2 {cid:8s} AP per fold {[round(m['AP'], 4) for m in res[cid]]}  mean {np.mean([m['AP'] for m in res[cid]]):.4f}"
              f"   [{time.time() - t0:.0f}s]")
    rows = []
    for cid in cand:
        aps = np.array([m["AP"] for m in res[cid]])
        dap = aps - np.array([m["AP"] for m in res["default"]])
        rows.append({"id": cid, "AP": aps.mean(), "AUC": np.mean([m["AUC"] for m in res[cid]]),
                     "recall@1%": np.mean([m["recall@1%"] for m in res[cid]]),
                     "recall@5%": np.mean([m["recall@5%"] for m in res[cid]]),
                     "dAP_mean": dap.mean(), "dAP_min": dap.min(), "dAP_max": dap.max(),
                     "positive_every_fold": bool(dap.min() > 0) if cid != "default" else None, **cfg[cid]})
    s2 = pd.DataFrame(rows).sort_values("AP", ascending=False)
    s2.round(5).to_csv(os.path.join(a.out, f"tune_stage2{sfx}.csv"), index=False)
    print("\nSTAGE 2 (all folds)")
    print(s2.drop(columns=list(d)).round(4).to_string(index=False))

    # 4 rule
    win = s2[s2.id != "default"].iloc[0]
    chosen = win["id"] if bool(win["positive_every_fold"]) else "default"
    print(f"\nbest searched config: {win['id']} (dAP mean {win['dAP_mean']:+.4f}, min {win['dAP_min']:+.4f}); rule -> use {chosen}")

    # 5 re-test history sets at the chosen parameters
    final_set, final_ap = a.set, float(s2.loc[s2.id == chosen, "AP"].iloc[0])
    extra = []
    for name in a.also_sets:
        ms = [run(cfg[chosen], name, j) for j in range(a.folds)]
        base_ap = np.array([m["AP"] for m in res[chosen]])
        dap = np.array([m["AP"] for m in ms]) - base_ap
        extra.append({"set": name, "AP": np.mean([m["AP"] for m in ms]), "dAP_mean": dap.mean(), "dAP_min": dap.min(),
                      "dAP_max": dap.max(), "positive_every_fold": bool(dap.min() > 0)})
        print(f"tuned params, set {name}: AP {extra[-1]['AP']:.4f}  dAP vs {a.set} {dap.mean():+.4f} (min {dap.min():+.4f})")
        if dap.min() > 0 and extra[-1]["AP"] > final_ap:
            final_set, final_ap = name, extra[-1]["AP"]
    if extra:
        pd.DataFrame(extra).round(5).to_csv(os.path.join(a.out, f"tune_sets{sfx}.csv"), index=False)

    json.dump({"model": KIND, "set": final_set, "regime": a.regime, "params": cfg[chosen], "chosen": chosen,
               "dev_AP": final_ap}, open(best_path, "w"), indent=1)
    print(f"\nchosen: set={final_set}, params={cfg[chosen]} (dev AP {final_ap:.4f}); wrote {best_path}")
    print("Next: python3 -I tune.py ... --final   (once)")


if __name__ == "__main__":
    main()
