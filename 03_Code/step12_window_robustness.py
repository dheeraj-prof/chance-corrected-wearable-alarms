"""
Paired detection-versus-chance comparison for four detection windows.
"""
import glob
import json
import os


import paths  # noqa: F401  (creates the output folders)
import pandas as pd

import evaluate as ev
from baseline_nightsignal import nightsignal
from step10_nightsignal_eval import episode_starts

HERE = os.path.dirname(os.path.abspath(__file__))
P = os.path.join(HERE, "..", "02_Data", "processed")
B = os.path.join(HERE, "..", "04_Results", "baselines")
pos = pd.read_csv(os.path.join(P, "labels_phase2.csv")).rename(columns={"user": "user_rec"})
usable = pos[(pos["data_covers_event"] == True) & (pos["good_days_before_event"] >= 21)]["user_rec"]
pos["device"] = pos["device_reported"].map(lambda d: "Fitbit" if d == "Fitbit" else "Apple/other")

ns, cs = [], []
for _, r in pos.iterrows():
    f = os.path.join(P, "nightly_phase2", f"{r['user_rec']}.csv")
    nd = pd.read_csv(f).dropna(subset=["date"])
    if len(nd) >= 28:
        for s in episode_starts(nightsignal(nd, fitbit=(r["device"] == "Fitbit"))["red"]):
            ns.append({"user_rec": r["user_rec"], "t": s.normalize()})
    j = json.load(open(os.path.join(B, "phase2", f"cusum_{r['user_rec']}.json")))
    for a in j["alarms"]:
        if a["causal_alarm_time"] not in (None, "NaT"):
            cs.append({"user_rec": r["user_rec"], "t": pd.Timestamp(a["causal_alarm_time"]).normalize()})
ns_users = {os.path.basename(f)[:-4] for f in glob.glob(os.path.join(P, "nightly_phase2", "*.csv"))
            if len(pd.read_csv(f).dropna(subset=["date"])) >= 28}
cs_users = {json.load(open(f))["user"] for f in glob.glob(os.path.join(B, "phase2", "cusum_*.json"))
            if json.load(open(f))["monitored_days"] > 0}
rows = []
for before, after in [(7, 7), (14, 7), (21, 7), (14, 14)]:
    ev.WIN_BEFORE, ev.WIN_AFTER = before, after
    for name, alarms, users in [("NightSignal (red>=4)", pd.DataFrame(ns), ns_users), ("CuSum (causal)", pd.DataFrame(cs), cs_users)]:
        for sub in ["all", "Fitbit", "Apple/other"]:
            l = pos[pos["user_rec"].isin(users)]
            if sub != "all":
                l = l[l["device"] == sub]
            r = ev.paired_vs_chance(alarms, l, "t", usable[usable.isin(l["user_rec"])])
            r.update({"detector": name, "devices": sub, "window": f"-{before} to +{after} d"})
            rows.append(r)
t = pd.DataFrame(rows)[["detector", "devices", "window", "n_paired", "sens_paired", "chance_paired", "difference"]]
t.to_csv(os.path.join(HERE, "..", "04_Results", "tables", "table4_window_robustness.csv"), index=False)
print(t.to_string(index=False))
