"""
Day-level AUROC of the resting-hour and night-hour personal model variants; all variants
are written to 04_Results/pdt/signal_variants_log.csv.
"""
import os


import paths  # noqa: F401  (creates the output folders)
import numpy as np
import pandas as pd

from pdt import features, ridge_fit, ridge_pred
from step5b_signal_check import auroc

HERE = os.path.dirname(os.path.abspath(__file__))
HOURLY = os.path.join(HERE, "..", "02_Data", "processed", "hourly_phase1")
LABELS = os.path.join(HERE, "..", "02_Data", "processed", "labels_phase1.csv")
OUTD = os.path.join(HERE, "..", "04_Results", "pdt")
BASE = 28
rng = np.random.default_rng(11)


def scores(h, variant):
    X = features(h)
    if variant == "rest":
        y = h["rhr_mean"].values
        valid = (h["rhr_n"].values >= 10) & ~np.isnan(y)
        min_h = 6
    else:
        y = h["hr_mean"].values
        valid = (h["hr_n"].values >= 30) & ~np.isnan(y) & (h.index.hour.values < 6)
        min_h = 4
    day = h.index.normalize()
    days = [d for d in sorted(day.unique()) if valid[day == d].sum() >= min_h]
    idx = {d: np.where((day == d) & valid)[0] for d in days}
    rows = []
    for i in range(BASE, len(days)):
        tr = np.concatenate([idx[d] for d in days[i - BASE:i]])
        m = ridge_fit(X[tr], y[tr])
        res = y[tr] - ridge_pred(m, X[tr])
        sig = 1.4826 * np.median(np.abs(res - np.median(res))) + 1e-6
        d = days[i]
        rows.append((d, float(np.mean((y[idx[d]] - ridge_pred(m, X[idx[d]])) / sig))))
    return pd.DataFrame(rows, columns=["day", variant])


def main():
    lab = pd.read_csv(LABELS, parse_dates=["event_date"])
    cache = os.path.join(OUTD, "signal_variants_daily.csv")
    if not os.path.exists(cache):
        frames = []
        for rec in lab["user_rec"]:
            h = pd.read_csv(os.path.join(HOURLY, f"{rec}.csv"), parse_dates=["hour"], index_col="hour")
            a, b = scores(h, "rest"), scores(h, "night")
            m = a.merge(b, on="day", how="outer"); m.insert(0, "user_rec", rec)
            frames.append(m)
        pd.concat(frames).to_csv(cache, index=False)
    d = pd.read_csv(cache, parse_dates=["day"])
    base = pd.read_csv(os.path.join(OUTD, "signal_check_daily.csv"), parse_dates=["day"])
    d = d.merge(base, on=["user_rec", "day"], how="outer").merge(
        lab[["user_rec", "group", "event_date", "data_covers_event", "good_days_before_event"]], on="user_rec")
    d["rel"] = (d["day"] - d["event_date"]).dt.days
    usable = (d["group"] == "COVID-19") & d["data_covers_event"].eq(True) & (d["good_days_before_event"] >= 21)
    log = []
    for window, lo, hi in [("event-7..+3", -7, 3), ("pre-symptomatic -7..-1", -7, -1)]:
        pos = d[usable & d["rel"].between(lo, hi)]
        neg = d[d["group"] == "Healthy"]
        for col, label in [("rhrz", "RHR z-score (reference)"), ("pdt", "V1 all-hour twin"),
                           ("rest", "V2 rest-twin"), ("night", "V3 night-twin")]:
            a = auroc(pos[col], neg[col])
            pu, nu = pos["user_rec"].unique(), neg["user_rec"].unique()
            boots = [auroc(pos.set_index("user_rec").loc[rng.choice(pu, len(pu))][col],
                           neg.set_index("user_rec").loc[rng.choice(nu, len(nu))][col]) for _ in range(500)]
            log.append({"window": window, "score": label, "auroc": round(a, 3),
                        "ci_low": round(np.percentile(boots, 2.5), 3),
                        "ci_high": round(np.percentile(boots, 97.5), 3)})
    log = pd.DataFrame(log)
    log.to_csv(os.path.join(OUTD, "signal_variants_log.csv"), index=False)
    print(log.to_string(index=False))


if __name__ == "__main__":
    main()
