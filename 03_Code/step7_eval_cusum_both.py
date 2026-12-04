"""
CuSum evaluation on Phase 1 and Phase 2 (all devices, Fitbit, Apple/other).
"""
import glob
import json
import os


import paths  # noqa: F401  (creates the output folders)
import pandas as pd

from evaluate import chance_level, evaluate, report

HERE = os.path.dirname(os.path.abspath(__file__))
B = os.path.join(HERE, "..", "04_Results", "baselines")
P = os.path.join(HERE, "..", "02_Data", "processed")


def phase2_tables():
    rows, alarms = [], []
    for f in glob.glob(os.path.join(B, "phase2", "cusum_*.json")):
        d = json.load(open(f))
        rows.append({"user_rec": d["user"], "monitored_days": d["monitored_days"], "device": d["device"]})
        for a in d["alarms"]:
            a["user_rec"] = d["user"]; alarms.append(a)
    summ = pd.DataFrame(rows)
    alm = pd.DataFrame(alarms) if alarms else pd.DataFrame(columns=["user_rec", "alarm_time", "causal_alarm_time"])
    pos = pd.read_csv(os.path.join(P, "labels_phase2.csv"))
    lab = summ[["user_rec", "device"]].merge(
        pos.rename(columns={"user": "user_rec"}), on="user_rec", how="left")
    lab["group"] = lab["event_date"].notna().map({True: "COVID-19", False: "Healthy"})
    usable = lab[(lab["data_covers_event"] == True) & (lab["good_days_before_event"] >= 21)]["user_rec"]
    summ = summ[summ["monitored_days"] > 0]
    lab = lab[lab["user_rec"].isin(summ["user_rec"])]
    return alm, summ, lab, usable


def main():
    rows = []
    lab1 = pd.read_csv(os.path.join(P, "labels_phase1.csv"))
    alm1 = pd.read_csv(os.path.join(B, "cusum_phase1_alarms.csv"))
    sum1 = pd.read_csv(os.path.join(B, "cusum_phase1_summary.csv"))
    use1 = lab1[(lab1["data_covers_event"] == True) & (lab1["good_days_before_event"] >= 21)]["user_rec"]
    alm2, sum2, lab2, use2 = phase2_tables()
    sets = [("Phase 1 (all Fitbit)", alm1, sum1, lab1, use1)]
    sets.append(("Phase 2 (all devices)", alm2, sum2, lab2, use2))
    fit = lab2["device"].eq("Fitbit")
    sets.append(("Phase 2 Fitbit", alm2, sum2, lab2[fit], use2))
    sets.append(("Phase 2 Apple/other", alm2, sum2, lab2[~fit], use2))
    for name, a, s, l, u in sets:
        u = pd.Series(u)[pd.Series(u).isin(l["user_rec"])]
        for col, tlabel in [("causal_alarm_time", "causal")]:
            per = evaluate(a, s, l, time_col=col)
            r = report(per, u, f"CuSum {tlabel} | {name}")
            r["chance_hit_rate"], r["chance_n"] = chance_level(a, l, col, u)
            rows.append(r)
    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(B, "cusum_headline_both.csv"), index=False)
    print(res.T.to_string())


if __name__ == "__main__":
    main()
