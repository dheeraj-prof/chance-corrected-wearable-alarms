"""
Day-level AUROC of the all-hour personal model score and the resting-HR z-score
(days event-7..+3 of usable COVID-19 recordings versus days of healthy recordings).
"""
import os


import paths  # noqa: F401  (creates the output folders)
import numpy as np
import pandas as pd

from pdt import features, ridge_fit, ridge_pred, MIN_HR_MIN, MIN_HOURS

HERE = os.path.dirname(os.path.abspath(__file__))
HOURLY = os.path.join(HERE, "..", "02_Data", "processed", "hourly_phase1")
LABELS = os.path.join(HERE, "..", "02_Data", "processed", "labels_phase1.csv")
OUT = os.path.join(HERE, "..", "04_Results", "pdt", "signal_check_daily.csv")
BASE = 28
rng = np.random.default_rng(11)


def daily_scores(h):
    X, y = features(h), h["hr_mean"].values
    valid = (h["hr_n"].values >= MIN_HR_MIN) & ~np.isnan(y)
    day = h.index.normalize()
    days = [d for d in sorted(day.unique()) if valid[day == d].sum() >= MIN_HOURS]
    idx = {d: np.where((day == d) & valid)[0] for d in days}
    rd = h["rhr_mean"].where(h["rhr_n"] >= 10).groupby(day).mean()
    rows = []
    for i in range(BASE, len(days)):
        past = days[i - BASE:i]
        tr = np.concatenate([idx[d] for d in past])
        m = ridge_fit(X[tr], y[tr])
        res_tr = y[tr] - ridge_pred(m, X[tr])
        sig = 1.4826 * np.median(np.abs(res_tr - np.median(res_tr))) + 1e-6
        d = days[i]
        pdt = float(np.mean((y[idx[d]] - ridge_pred(m, X[idx[d]])) / sig))
        pr = rd.reindex(past).dropna()
        rz = (rd.get(d, np.nan) - pr.mean()) / (pr.std() + 1e-6) if len(pr) >= 14 else np.nan
        rows.append((d, pdt, rz))
    return pd.DataFrame(rows, columns=["day", "pdt", "rhrz"])


def auroc(pos, neg):
    pos, neg = np.asarray(pos), np.asarray(neg)
    pos, neg = pos[~np.isnan(pos)], neg[~np.isnan(neg)]
    allv = np.concatenate([pos, neg])
    ranks = pd.Series(allv).rank().values
    return (ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def main():
    lab = pd.read_csv(LABELS, parse_dates=["event_date"])
    if not os.path.exists(OUT):
        frames = []
        for _, r in lab.iterrows():
            h = pd.read_csv(os.path.join(HOURLY, f"{r['user_rec']}.csv"), parse_dates=["hour"], index_col="hour")
            ds = daily_scores(h)
            ds.insert(0, "user_rec", r["user_rec"])
            frames.append(ds)
        pd.concat(frames).to_csv(OUT, index=False)
    d = pd.read_csv(OUT, parse_dates=["day"]).merge(lab[["user_rec", "group", "event_date",
                                                         "data_covers_event", "good_days_before_event"]], on="user_rec")
    d["rel"] = (d["day"] - d["event_date"]).dt.days
    usable = (d["group"] == "COVID-19") & d["data_covers_event"].eq(True) & (d["good_days_before_event"] >= 21)
    pos = d[usable & d["rel"].between(-7, 3)]
    neg = d[d["group"] == "Healthy"]
    for col in ["pdt", "rhrz"]:
        a = auroc(pos[col], neg[col])
        pu, nu = pos["user_rec"].unique(), neg["user_rec"].unique()
        boots = []
        for _ in range(500):
            bp = pos.set_index("user_rec").loc[rng.choice(pu, len(pu))][col]
            bn = neg.set_index("user_rec").loc[rng.choice(nu, len(nu))][col]
            boots.append(auroc(bp, bn))
        print(f"{col}: AUROC {a:.3f} [{np.percentile(boots,2.5):.3f}, {np.percentile(boots,97.5):.3f}]"
              f"  pos days {pos[col].notna().sum()}, neg days {neg[col].notna().sum()}")
    prof = d[usable & d["rel"].between(-14, 14)].groupby("rel")[["pdt", "rhrz"]].mean().round(2)
    print(prof.T.to_string())


if __name__ == "__main__":
    main()
