"""
Independent recomputation of the headline Phase 2 numbers without evaluate.py.
"""
import glob
import json
import os


import paths  # noqa: F401  (creates the output folders)
import numpy as np
import pandas as pd

from baseline_nightsignal import nightsignal

HERE = os.path.dirname(os.path.abspath(__file__))
P = os.path.join(HERE, "..", "02_Data", "processed")
B = os.path.join(HERE, "..", "04_Results", "baselines")
lab = pd.read_csv(os.path.join(P, "labels_phase2.csv"))
lab = lab[(lab["data_covers_event"] == True) & (lab["good_days_before_event"] >= 21)]


def check(alarm_dict, first_day, last_day, base=28):
    det, ch = [], []
    for _, r in lab.iterrows():
        u = r["user"]
        if u not in alarm_dict:
            continue
        ev = pd.Timestamp(r["event_date"]).normalize()
        al = sorted(pd.Timestamp(a).normalize() for a in alarm_dict[u])
        hit = lambda c: any(c - pd.Timedelta(days=14) <= a <= c + pd.Timedelta(days=7) for a in al)
        s = pd.Timestamp(first_day[u]) + pd.Timedelta(days=base + 14)
        e = pd.Timestamp(last_day[u]) - pd.Timedelta(days=7)
        fakes = [f for f in pd.date_range(s, e)
                 if f + pd.Timedelta(days=7) < ev - pd.Timedelta(days=21) or f - pd.Timedelta(days=14) > ev + pd.Timedelta(days=42)]
        if len(fakes) < 7:
            continue
        det.append(hit(ev)); ch.append(np.mean([hit(f) for f in fakes]))
    return len(det), np.mean(det), np.mean(ch)


first = dict(zip(lab["user"], lab["hr_first"])); last = dict(zip(lab["user"], lab["hr_last"]))

# NightSignal red >= 4, episode starts
ns_alarms = {}
for u, dev in zip(lab["user"], lab["device_reported"]):
    f = os.path.join(P, "nightly_phase2", f"{u}.csv")
    nd = pd.read_csv(f).dropna(subset=["date"])
    if len(nd) < 28:
        continue
    reds = sorted(pd.Timestamp(d) for d in nightsignal(nd, fitbit=(dev == "Fitbit"))["red"])
    starts = [d for i, d in enumerate(reds) if i == 0 or (d - reds[i - 1]).days > 2]
    ns_alarms[u] = starts
n, d, c = check(ns_alarms, first, last)
print(f"NightSignal red>=4, all devices: n={n} detected={d:.2f} chance={c:.2f} diff={d-c:.2f}")

# CuSum causal alarms
cs_alarms = {}
for f in glob.glob(os.path.join(B, "phase2", "cusum_*.json")):
    j = json.load(open(f))
    if j["monitored_days"] > 0:
        cs_alarms[j["user"]] = [a["causal_alarm_time"] for a in j["alarms"] if a["causal_alarm_time"] not in (None, "NaT")]
n, d, c = check(cs_alarms, first, last)
print(f"CuSum causal, all devices:      n={n} detected={d:.2f} chance={c:.2f} diff={d-c:.2f}")

# False alarms per 30 days for NightSignal among people without reported infection (>= 28 nights)
pos = set(pd.read_csv(os.path.join(P, "labels_phase2.csv"))["user"])
dev = {json.load(open(f))["user"]: json.load(open(f))["device"] for f in glob.glob(os.path.join(B, "phase2", "cusum_*.json"))}
rates = []
for f in glob.glob(os.path.join(P, "nightly_phase2", "*.csv")):
    u = os.path.basename(f)[:-4]
    if u in pos:
        continue
    nd = pd.read_csv(f).dropna(subset=["date"])
    if len(nd) < 28:
        continue
    out = nightsignal(nd, fitbit=(dev.get(u) == "Fitbit"))
    reds = sorted(pd.Timestamp(d) for d in out["red"])
    k = sum(1 for i, d in enumerate(reds) if i == 0 or (d - reds[i - 1]).days > 2)
    rates.append(30 * k / out["nights"])
print(f"NightSignal false alarm episodes per 30 d (no reported infection): mean {np.mean(rates):.2f} over {len(rates)} people")
print("\nStored values (table2):")
print(pd.read_csv(os.path.join(HERE, "..", "04_Results", "tables", "table2_detectors_vs_chance.csv")).query("Devices=='all'").to_string(index=False))
