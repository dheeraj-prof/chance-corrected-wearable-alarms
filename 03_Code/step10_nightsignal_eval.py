"""
NightSignal on both cohorts for red thresholds 3-8 bpm: detection, false alarms and paired
chance level. Alarm = start of an alert episode (gap <= 1 night), issued at 07:00.
Output: 04_Results/baselines/nightsignal_curve.csv
"""
import glob
import json
import os


import paths  # noqa: F401  (creates the output folders)
import numpy as np
import pandas as pd

from baseline_nightsignal import nightsignal
from evaluate import evaluate, paired_vs_chance, report

HERE = os.path.dirname(os.path.abspath(__file__))
P = os.path.join(HERE, "..", "02_Data", "processed")
B = os.path.join(HERE, "..", "04_Results", "baselines")
THRESHOLDS = [3, 4, 5, 6, 8]
MIN_NIGHTS = 28


def episode_starts(dates):
    ds = sorted(pd.Timestamp(d) for d in dates)
    starts, prev = [], None
    for d in ds:
        if prev is None or (d - prev).days > 2:
            starts.append(d)
        prev = d
    return starts


def run(phase, labels, device_of):
    data = {}
    for f in glob.glob(os.path.join(P, f"nightly_phase{phase}", "*.csv")):
        uid = os.path.basename(f)[:-4]
        nd = pd.read_csv(f).dropna(subset=["date"])
        if len(nd) >= MIN_NIGHTS:
            data[uid] = nd
    rows = []
    for thr in THRESHOLDS:
        alarms, summ = [], []
        for uid, nd in data.items():
            out = nightsignal(nd, fitbit=(device_of.get(uid, "Fitbit") == "Fitbit"), yellow=thr - 1, red=thr)
            for s in episode_starts(out["red"]):
                alarms.append({"user_rec": uid, "alarm_time": s + pd.Timedelta(hours=7)})
            summ.append({"user_rec": uid, "monitored_days": out["nights"]})
        a = pd.DataFrame(alarms, columns=["user_rec", "alarm_time"])
        s = pd.DataFrame(summ)
        lab = labels[labels["user_rec"].isin(s["user_rec"])]
        usable = lab[(lab["data_covers_event"] == True) & (lab["good_days_before_event"] >= 21)]["user_rec"]
        subsets = [("all", lab)]
        if phase == "2":
            subsets += [("Fitbit", lab[lab["device"].eq("Fitbit")]), ("Apple/other", lab[~lab["device"].eq("Fitbit")])]
        for sub, l in subsets:
            u = usable[usable.isin(l["user_rec"])]
            per = evaluate(a, s, l, time_col="alarm_time")
            r = report(per, u, f"NightSignal red>={thr} | Phase {phase} {sub}")
            r.update(paired_vs_chance(a, l, "alarm_time", u))
            r.update({"phase": phase, "subset": sub, "threshold": thr})
            rows.append(r)
            print(r["method"], "| sens", r["sensitivity"], "| FA/30d", r["healthy_false_alarms_per_30d"],
                  "| paired", r["n_paired"], r["sens_paired"], "vs chance", r["chance_paired"], "diff", r["difference"], flush=True)
    return rows


def main():
    lab1 = pd.read_csv(os.path.join(P, "labels_phase1.csv"))
    lab1["device"] = "Fitbit"
    pos = pd.read_csv(os.path.join(P, "labels_phase2.csv")).rename(columns={"user": "user_rec"})
    dev = {}
    for f in glob.glob(os.path.join(B, "phase2", "cusum_*.json")):
        d = json.load(open(f)); dev[d["user"]] = d["device"] or "unknown"
    for _, r in pos.iterrows():
        dev[r["user_rec"]] = "Fitbit" if r["device_reported"] == "Fitbit" else "Apple"
    ids2 = [os.path.basename(f)[:-4] for f in glob.glob(os.path.join(P, "nightly_phase2", "*.csv"))]
    lab2 = pd.DataFrame({"user_rec": ids2}).merge(pos, on="user_rec", how="left")
    lab2["group"] = lab2["event_date"].notna().map({True: "COVID-19", False: "Healthy"})
    lab2["device"] = lab2["user_rec"].map(dev).fillna("unknown")
    rows = run("1", lab1, {u: "Fitbit" for u in lab1["user_rec"]}) + run("2", lab2, dev)
    pd.DataFrame(rows).to_csv(os.path.join(B, "nightsignal_curve.csv"), index=False)


if __name__ == "__main__":
    main()
