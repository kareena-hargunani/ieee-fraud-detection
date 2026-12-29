#!/usr/bin/env python3
"""Precision-recall and ROC curves for one validation fold of the IEEE-CIS fraud project (no labels used to fit anything new).

Purpose: show why average precision (AP) is the primary metric. The same model scores on the same fold; the figure
puts its precision-recall curve next to its ROC curve and marks the 1% and 5% alert rates on both, so the drop in
precision between them can be compared with how little the ROC curve moves.

Panels: (1) precision-recall curve, with the fraud rate as the no-skill line; (2) ROC curve.
Uses the same time-forward folds and the same model as ablation.py (fit on rows up to the fold boundary).

Outputs (in --out): curves<tag>.png, curves_points<tag>.csv (recall, precision and false positive rate at each alert rate)
Usage: python3 -I curves.py --transaction train_transaction.csv --identity train_identity.csv --out eda_out
       options: --set none --regime all --fold -1 (last) --tuned (use tune_best.json) --tag ""
"""
import argparse
import os
import sys
import warnings

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve

import ablation as ab

ALERTS = (0.01, 0.05)
BLUE, ORANGE, GREY = "#2a6fbb", "#d9622b", "#8a8f98"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--transaction", required=True)
    ap.add_argument("--identity", required=True)
    ap.add_argument("--out", default="eda_out")
    ap.add_argument("--train-frac", type=float, default=0.7)
    ap.add_argument("--fit-frac", type=float, default=0.5)
    ap.add_argument("--folds", type=int, default=3)
    ap.add_argument("--fold", type=int, default=-1, help="which fold to plot; -1 = the last (newest) fold")
    ap.add_argument("--set", default="none")
    ap.add_argument("--regime", default="all")
    ap.add_argument("--tuned", action="store_true", help="use the parameters in tune_best.json (set and regime too) instead of the defaults")
    ap.add_argument("--n-jobs", type=int, default=-1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--drop-groups", nargs="*", default=[], choices=["C", "D", "V"])
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    sfx = f"_{a.tag}" if a.tag else ""
    warnings.filterwarnings("ignore")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        raise SystemExit("matplotlib is needed: pip install matplotlib")

    if a.tuned:
        import json
        import tune
        info = json.load(open(os.path.join(a.out, "tune_best.json")))
        a.set, a.regime = info["set"], info["regime"]
        ab.make_model = lambda seed, n_jobs: (tune.build(info["params"], seed, n_jobs), tune.KIND)
    df, base, cat_cols, sets, need = ab.load(a)
    y = df["isFraud"].to_numpy(int)
    dt = df["TransactionDT"].to_numpy()
    dev = np.flatnonzero(dt <= np.quantile(dt, a.train_frac))
    dd = dt[dev]
    bounds = np.quantile(dd, [a.fit_frac + (1 - a.fit_frac) * j / a.folds for j in range(a.folds + 1)])
    bounds[-1] = dd.max()
    j = a.fold % a.folds
    fit_pos = dev[dt[dev] <= bounds[j]]
    val_pos = dev[(dt[dev] > bounds[j]) & (dt[dev] <= bounds[j + 1])]
    m, _, _, kind = ab.run_config(df, base, cat_cols, sets, a.set, a.regime, fit_pos, val_pos, y, a)
    yv, p = ab.LAST["y"], ab.LAST["p"]
    prev = yv.mean()
    ap_, auc_ = average_precision_score(yv, p), roc_auc_score(yv, p)
    print(f"model {kind}; fold {j}; set {a.set}; regime {a.regime}; n_val {len(yv):,}; "
          f"fraud rate {prev:.4f}; AP {ap_:.4f}; ROC-AUC {auc_:.4f}")

    order = np.argsort(-p, kind="stable")
    pts = []
    for q in ALERTS:
        top = order[:max(1, int(len(yv) * q))]
        tp = yv[top].sum()
        pts.append({"alert_rate": q, "recall": tp / yv.sum(), "precision": tp / len(top),
                    "false_positive_rate": (len(top) - tp) / (len(yv) - yv.sum())})
    pts = pd.DataFrame(pts)
    pts.round(5).to_csv(os.path.join(a.out, f"curves_points{sfx}.csv"), index=False)
    print(pts.round(4).to_string(index=False))

    pr, rc, _ = precision_recall_curve(yv, p)
    fpr, tpr, _ = roc_curve(yv, p)
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 4.6))
    for a_ in ax:
        a_.spines[["top", "right"]].set_visible(False)
        a_.grid(alpha=0.25, linewidth=0.6)

    ax[0].plot(rc, pr, color=BLUE, lw=1.8)
    ax[0].axhline(prev, color=GREY, ls="--", lw=1)
    ax[0].text(0.5, prev + 0.02, f"no skill = fraud rate {prev:.3f}", ha="center", va="bottom", color=GREY, fontsize=9)
    ax[0].set(xlabel="Recall", ylabel="Precision", xlim=(0, 1), ylim=(0, 1.15),
              title=f"Precision-recall curve (AP {ap_:.3f})")
    ax[1].plot(fpr, tpr, color=BLUE, lw=1.8)
    ax[1].plot([0, 1], [0, 1], color=GREY, ls="--", lw=1)
    ax[1].text(0.62, 0.52, "no skill", color=GREY, fontsize=9, rotation=33)
    ax[1].set(xlabel="False positive rate", ylabel="True positive rate (recall)", xlim=(0, 1), ylim=(0, 1.02),
              title=f"ROC curve (AUC {auc_:.3f})")
    for r in pts.itertuples():
        lab = f"{r.alert_rate:.0%} alert rate"
        for k, (x, yy) in enumerate([(r.recall, r.precision), (r.false_positive_rate, r.recall)]):
            ax[k].plot([x], [yy], "o", color=ORANGE, ms=7, zorder=5)
            off = (10, 12) if k == 0 else (10, -4 if r.alert_rate == ALERTS[0] else -22)
            ax[k].annotate(f"{lab}\n" + (f"precision {r.precision:.2f}" if k == 0 else f"recall {r.recall:.2f}"),
                           (x, yy), xytext=off, textcoords="offset points", ha="left",
                           va="bottom" if k == 0 else "top", fontsize=9, color="#222222",
                           bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.85))
    fig.suptitle(f"{kind}, set '{a.set}', fold {j}: the same ranking on both curves (orange = top 1% and 5% reviewed)", fontsize=11)
    fig.tight_layout()
    out = os.path.join(a.out, f"curves{sfx}.png")
    fig.savefig(out, dpi=160)
    print(f"wrote {out} and curves_points{sfx}.csv to {a.out}/")


if __name__ == "__main__":
    main()
