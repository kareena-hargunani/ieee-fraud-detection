#!/usr/bin/env python3
"""Time EDA + card-overlap check for the IEEE-CIS transaction data.

Train window = rows with TransactionDT <= the --train-frac quantile of TransactionDT
(same cutoff rule as the other scripts). Anything that uses isFraud is computed on
the train window only; counts, coverage and card-overlap shares use no labels and
cover all rows.

Outputs (in --out)
  time_first_week_hourly.csv   hourly count / amount sum / median amount, first 7 days
  time_hour_of_day.csv         hour-of-day (DT//3600 % 24): count, fraud rate, Wilson CI (train)
  time_hour_profile_groups.csv share of each group's rows by hour: all, addr2==87, other addr2,
                               addr2 missing, and each ProductCD (all rows, no labels)
  time_day_of_week.csv         (DT//86400 % 7): count, fraud rate, Wilson CI (train)
  time_weekly.csv              per week: rows, identity coverage (all rows); fraud rates overall /
                               identity-present / no-identity-record (train-window rows only)
  card_overlap.csv             validation rows: share whose card1 was seen in the train window,
                               by validation week
  card_history_buckets.csv     rows by number of strictly earlier transactions on the same card1
                               (fraud rate for train-window rows only)
  time_summary.txt             printed summary
  time_*.png                   plots (skipped with --no-plots or if matplotlib is missing)

Caveats
  * TransactionDT is an offset from an unknown reference date. "Hour" and "day of week" are
    relative labels; the unknown shift does not matter for tree models but you cannot read
    the trough as local clock time. Mixed time zones blur the trough rather than shift it.
  * week = TransactionDT // 604800, which matches the earlier time_profile.csv. The first
    and last weeks are partial.
  * prior_txn counts strictly earlier rows of the same card1 (ties in TransactionDT broken by
    TransactionID). History is left-censored at the start of the data, so early rows
    look cold-start even for old cards.

Usage
  python3 -I time_eda.py --transaction train_transaction.csv --identity train_identity.csv --out eda_out
"""
import argparse
import os

import numpy as np
import pandas as pd


def wilson(k, n, z=1.959964):
    k, n = np.asarray(k, float), np.asarray(n, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        p = k / n
        d = 1 + z * z / n
        c = (p + z * z / (2 * n)) / d
        h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def fraud_table(df, key):
    g = df.groupby(key).agg(n=("isFraud", "size"), n_fraud=("isFraud", "sum")).reset_index()
    g["fraud_rate_pct"] = 100 * g.n_fraud / g.n
    lo, hi = wilson(g.n_fraud, g.n)
    g["ci_low_pct"], g["ci_high_pct"] = 100 * lo, 100 * hi
    g["share_of_rows_pct"] = 100 * g.n / g.n.sum()
    return g


def trough(share):
    """Hour (0-23) whose 3-hour circular window has the smallest share; returns centre hour."""
    s = np.asarray(share, float)
    w = s + np.roll(s, -1) + np.roll(s, -2)
    return int((np.argmin(w) + 1) % 24)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--transaction", required=True)
    ap.add_argument("--identity", required=True)
    ap.add_argument("--out", default="eda_out")
    ap.add_argument("--train-frac", type=float, default=0.7)
    ap.add_argument("--no-plots", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    header = pd.read_csv(a.transaction, nrows=0).columns
    want = ["TransactionID", "TransactionDT", "isFraud", "TransactionAmt", "card1", "ProductCD", "addr2"]
    tx = pd.read_csv(a.transaction, usecols=[c for c in want if c in header])
    ident = pd.read_csv(a.identity, usecols=["TransactionID"])
    tx["has_identity"] = tx["TransactionID"].isin(ident["TransactionID"])
    tx = tx.sort_values(["TransactionDT", "TransactionID"]).reset_index(drop=True)

    cutoff = tx["TransactionDT"].quantile(a.train_frac)
    tx["is_train"] = tx["TransactionDT"] <= cutoff
    tx["hour"] = (tx["TransactionDT"] // 3600) % 24
    tx["dow"] = (tx["TransactionDT"] // 86400) % 7
    tx["week"] = tx["TransactionDT"] // (7 * 86400)
    train = tx[tx.is_train]
    val = tx[~tx.is_train]

    lines = [f"rows {len(tx):,}; train window {len(train):,} rows (DT <= {cutoff:,.0f}, "
             f"through week {int(train.week.max())}); validation {len(val):,} rows "
             f"(weeks {int(val.week.min())}-{int(val.week.max())})"]

    # first-week hourly
    fw = tx[(tx.TransactionDT >= 86400) & (tx.TransactionDT < 86400 + 7 * 86400)].copy()
    fw["hour_idx"] = (fw.TransactionDT - 86400) // 3600
    fwh = fw.groupby("hour_idx").agg(n=("TransactionID", "size"), amount_sum=("TransactionAmt", "sum"),
                                     amount_median=("TransactionAmt", "median")).reset_index()
    fwh.to_csv(os.path.join(a.out, "time_first_week_hourly.csv"), index=False)

    # hour of day + dow (train, with labels)
    hod = fraud_table(train, "hour")
    hod.round(4).to_csv(os.path.join(a.out, "time_hour_of_day.csv"), index=False)
    dow = fraud_table(train, "dow")
    dow.round(4).to_csv(os.path.join(a.out, "time_day_of_week.csv"), index=False)

    # hour profile by group (all rows, no labels)
    groups = {"all": tx}
    if "addr2" in tx:
        groups["addr2 == 87"] = tx[tx.addr2 == 87]
        groups["addr2 other"] = tx[tx.addr2.notna() & (tx.addr2 != 87)]
        groups["addr2 missing"] = tx[tx.addr2.isna()]
    if "ProductCD" in tx:
        for p, g in tx.groupby("ProductCD"):
            groups[f"ProductCD {p}"] = g
    rows, trough_lines = [], []
    for name, g in groups.items():
        if len(g) < 500:
            continue
        cnt = g.groupby("hour").size().reindex(range(24), fill_value=0)
        share = cnt / cnt.sum()
        for h in range(24):
            rows.append({"group": name, "hour": h, "n": int(cnt[h]), "share_pct": 100 * share[h]})
        trough_lines.append(f"  {name:<16} n={len(g):>8,}  trough(3h) centred at hour {trough(share.values):>2}  "
                            f"peak hour {int(share.values.argmax()):>2}  peak/trough share ratio "
                            f"{share.max() / max(share.min(), 1e-9):.1f}")
    prof = pd.DataFrame(rows)
    prof.round(4).to_csv(os.path.join(a.out, "time_hour_profile_groups.csv"), index=False)
    lines += ["", "hour-of-day profile by group (hour = DT//3600 % 24, relative clock):"] + trough_lines
    lines.append("  if the trough hour differs across groups, time zones are mixed.")

    lo = hod.loc[hod.fraud_rate_pct.idxmin()]
    hi_ = hod.loc[hod.fraud_rate_pct.idxmax()]
    lines += ["", f"fraud rate by hour (train): min {lo.fraud_rate_pct:.2f}% at hour {int(lo.hour)} (n={int(lo.n):,}); "
                  f"max {hi_.fraud_rate_pct:.2f}% at hour {int(hi_.hour)} (n={int(hi_.n):,})",
              "fraud rate by day-of-week index (train): " +
              ", ".join(f"{int(r.dow)}:{r.fraud_rate_pct:.2f}%" for r in dow.itertuples())]

    # weekly
    wk = tx.groupby("week").agg(n_rows=("TransactionID", "size"), n_in_train=("is_train", "sum"),
                                pct_has_identity=("has_identity", lambda s: 100 * s.mean())).reset_index()
    tr = train.groupby("week").agg(n_train=("isFraud", "size"), fraud_rate_pct=("isFraud", lambda s: 100 * s.mean())).reset_index()
    pr = train[train.has_identity].groupby("week").agg(n_present=("isFraud", "size"),
                                                       fraud_rate_present_pct=("isFraud", lambda s: 100 * s.mean())).reset_index()
    nr = train[~train.has_identity].groupby("week").agg(n_no_record=("isFraud", "size"),
                                                        fraud_rate_no_record_pct=("isFraud", lambda s: 100 * s.mean())).reset_index()
    wk = wk.merge(tr, on="week", how="left").merge(pr, on="week", how="left").merge(nr, on="week", how="left")
    # hide fraud stats for weeks with fewer than 200 train rows (partial boundary week)
    small = wk.n_train.fillna(0) < 200
    for c in ["fraud_rate_pct", "fraud_rate_present_pct", "fraud_rate_no_record_pct"]:
        wk.loc[small, c] = np.nan
    wk.round(3).to_csv(os.path.join(a.out, "time_weekly.csv"), index=False)
    lines += ["", "weekly (see time_weekly.csv): identity coverage % by week: " +
              " ".join(f"{int(r.week)}:{r.pct_has_identity:.0f}" for r in wk.itertuples())]
    if wk.fraud_rate_present_pct.notna().any():
        lines.append("train-window fraud rate % in identity-present rows by week: " +
                     " ".join(f"{int(r.week)}:{r.fraud_rate_present_pct:.1f}" for r in wk.itertuples()
                              if pd.notna(r.fraud_rate_present_pct)))
        lines.append("train-window fraud rate % in no-identity-record rows by week: " +
                     " ".join(f"{int(r.week)}:{r.fraud_rate_no_record_pct:.1f}" for r in wk.itertuples()
                              if pd.notna(r.fraud_rate_no_record_pct)))

    # card overlap
    if "card1" in tx:
        tx["prior_txn"] = tx.groupby("card1").cumcount()
        train = tx[tx.is_train]
        val = tx[~tx.is_train]
        train_cards = set(train.card1.unique())
        val = val.assign(seen_in_train=val.card1.isin(train_cards))
        n_val = len(val)
        lines += ["", "card1 overlap (validation rows; no labels used):",
                  f"  rows whose card1 appears in the train window: {100 * val.seen_in_train.mean():.1f}%",
                  f"  rows with >=1 earlier transaction on the card (train or earlier validation): "
                  f"{100 * (val.prior_txn >= 1).mean():.1f}%",
                  f"  rows with >=5 earlier transactions: {100 * (val.prior_txn >= 5).mean():.1f}%",
                  f"  distinct validation cards: {val.card1.nunique():,}; "
                  f"of which seen in train: {100 * val.drop_duplicates('card1').seen_in_train.mean():.1f}%"]
        ov = val.groupby("week").agg(n_val_rows=("card1", "size"),
                                     pct_seen_in_train=("seen_in_train", lambda s: 100 * s.mean()),
                                     pct_any_prior=("prior_txn", lambda s: 100 * (s >= 1).mean()),
                                     pct_prior_5plus=("prior_txn", lambda s: 100 * (s >= 5).mean())).reset_index()
        ov.round(2).to_csv(os.path.join(a.out, "card_overlap.csv"), index=False)

        bins = [-1, 0, 1, 4, 9, 24, np.inf]
        labels = ["0", "1", "2-4", "5-9", "10-24", "25+"]
        tx["prior_bucket"] = pd.cut(tx.prior_txn, bins=bins, labels=labels)
        b_all = tx.groupby("prior_bucket", observed=False).size().rename("n_all_rows")
        b_val = tx[~tx.is_train].groupby("prior_bucket", observed=False).size().rename("n_validation_rows")
        t = tx[tx.is_train].groupby("prior_bucket", observed=False).agg(
            n_train_rows=("isFraud", "size"), n_fraud_train=("isFraud", "sum")).reset_index()
        t["fraud_rate_train_pct"] = 100 * t.n_fraud_train / t.n_train_rows
        t = t.merge(b_all.reset_index(), on="prior_bucket").merge(b_val.reset_index(), on="prior_bucket")
        t.round(3).to_csv(os.path.join(a.out, "card_history_buckets.csv"), index=False)
        lines += ["  train-window fraud rate by number of earlier transactions on the card "
                  "(left-censored at the start of the data):"]
        lines += [f"    prior {r.prior_bucket:>5}: {int(r.n_train_rows):>8,} rows, fraud {r.fraud_rate_train_pct:.2f}%"
                  for r in t.itertuples()]

    txt = "\n".join(lines)
    open(os.path.join(a.out, "time_summary.txt"), "w").write(txt + "\n")
    print(txt)

    if not a.no_plots:
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
        except Exception as e:  # noqa: BLE001
            print(f"\n(plots skipped: {e})")
            return
        c1, c2, c3 = "#2a6f97", "#d1495b", "#6c757d"

        fig, ax = plt.subplots(2, 1, figsize=(11, 6), sharex=True)
        ax[0].plot(fwh.hour_idx, fwh.n, color=c1, lw=1.2)
        ax[0].set_ylabel("transactions per hour")
        ax[0].set_title("First 7 days of data, hourly (hour 0 = first 24h block after TransactionDT=86400)")
        ax[1].plot(fwh.hour_idx, fwh.amount_sum, color=c3, lw=1.2)
        ax[1].set_ylabel("total amount per hour")
        ax[1].set_xlabel("hours since TransactionDT = 86400")
        for x in ax:
            x.set_xticks(range(0, 169, 24))
            x.grid(alpha=0.25)
        fig.tight_layout()
        fig.savefig(os.path.join(a.out, "time_first_week.png"), dpi=130)
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(9, 4.5))
        pal = {"all": "black", "addr2 == 87": c1, "addr2 other": c2, "addr2 missing": c3}
        for name in ["all", "addr2 == 87", "addr2 other", "addr2 missing"]:
            g = prof[prof.group == name]
            if len(g):
                ax.plot(g.hour, g.share_pct, marker="o", ms=3, lw=1.5 if name != "all" else 2.2,
                        color=pal[name], label=name)
        ax.set_xlabel("hour of day (relative clock)")
        ax.set_ylabel("% of group's transactions")
        ax.set_xticks(range(0, 24, 2))
        ax.set_title("Hour-of-day profile by addr2 group")
        ax.grid(alpha=0.25)
        ax.legend()
        fig.tight_layout()
        fig.savefig(os.path.join(a.out, "time_hour_profile.png"), dpi=130)
        plt.close(fig)

        fig, ax = plt.subplots(1, 2, figsize=(11, 4))
        ax[0].errorbar(hod.hour, hod.fraud_rate_pct,
                       yerr=[hod.fraud_rate_pct - hod.ci_low_pct, hod.ci_high_pct - hod.fraud_rate_pct],
                       fmt="o-", ms=3, color=c2, ecolor="#e9a3ac", capsize=2)
        ax[0].set_xlabel("hour of day (relative clock)")
        ax[0].set_ylabel("fraud rate % (train window)")
        ax[0].set_title("Fraud rate by hour, 95% Wilson CI")
        ax[1].errorbar(dow.dow, dow.fraud_rate_pct,
                       yerr=[dow.fraud_rate_pct - dow.ci_low_pct, dow.ci_high_pct - dow.fraud_rate_pct],
                       fmt="o-", ms=4, color=c2, ecolor="#e9a3ac", capsize=2)
        ax[1].set_xlabel("day-of-week index (relative)")
        ax[1].set_title("Fraud rate by day-of-week index")
        for x in ax:
            x.grid(alpha=0.25)
        fig.tight_layout()
        fig.savefig(os.path.join(a.out, "time_fraud_by_hour_dow.png"), dpi=130)
        plt.close(fig)

        fig, ax = plt.subplots(2, 1, figsize=(11, 6.5), sharex=True)
        ax[0].plot(wk.week, wk.pct_has_identity, marker="o", ms=3, color=c1)
        ax[0].set_ylabel("% rows with identity record")
        ax[0].set_title("Identity coverage and fraud rate by week")
        ax[1].plot(wk.week, wk.fraud_rate_present_pct, marker="o", ms=3, color=c2, label="identity-present rows")
        ax[1].plot(wk.week, wk.fraud_rate_no_record_pct, marker="o", ms=3, color=c3, label="no identity record")
        ax[1].plot(wk.week, wk.fraud_rate_pct, marker="o", ms=3, color="black", lw=1, label="all rows")
        ax[1].set_ylabel("fraud rate % (train window only)")
        ax[1].set_xlabel("week (TransactionDT // 604800)")
        ax[1].legend()
        for x in ax:
            x.grid(alpha=0.25)
            x.axvline(4, color="#aaaaaa", ls="--", lw=1)
        fig.tight_layout()
        fig.savefig(os.path.join(a.out, "time_weekly.png"), dpi=130)
        plt.close(fig)
        print(f"\nplots written to {a.out}/: time_first_week.png, time_hour_profile.png, "
              f"time_fraud_by_hour_dow.png, time_weekly.png")


if __name__ == "__main__":
    main()
