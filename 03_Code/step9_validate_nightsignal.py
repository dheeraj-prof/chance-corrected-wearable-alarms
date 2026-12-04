"""
Compare NightSignal alert days of the port with the published alert days (Source Data
Fig. 4A/4B) under several window definitions.
"""
import os


import paths  # noqa: F401  (creates the output folders)
import numpy as np
import pandas as pd

from baseline_nightsignal import nightsignal

HERE = os.path.dirname(os.path.abspath(__file__))
P = os.path.join(HERE, "..", "02_Data", "processed")
lab = pd.read_csv(os.path.join(P, "labels_phase2.csv"), parse_dates=["event_date"])
pub = lab[["user", "published_nightsignal_alert_day", "event_date", "device_reported"]].copy()

rows = []
for _, r in pub.iterrows():
    f = os.path.join(P, "nightly_phase2", f"{r['user']}.csv")
    nd = pd.read_csv(f) if os.path.exists(f) else pd.DataFrame(columns=["date", "avg_int"])
    nd = nd.dropna(subset=["date"])
    res = nightsignal(nd, fitbit=(r["device_reported"] == "Fitbit"))
    rel = lambda ds: sorted((pd.Timestamp(d) - r["event_date"]).days for d in ds)
    red, both = rel(res["red"]), rel(res["red"] + res["yellow"])
    row = {"user": r["user"], "published": r["published_nightsignal_alert_day"], "nights": res["nights"]}
    for name, lst in [("red", red), ("redyellow", both)]:
        for lo, hi in [(-21, 7), (-21, 0), (-14, 7), (-10, 7)]:
            w = [x for x in lst if lo <= x <= hi]
            row[f"{name}_{lo}_{hi}"] = w[0] if w else np.nan
    rows.append(row)
d = pd.DataFrame(rows)
d.to_csv(os.path.join(HERE, "..", "04_Results", "baselines", "nightsignal_validation.csv"), index=False)
print("published: alert in", d["published"].notna().sum(), "of", len(d))
for c in [c for c in d.columns if c.startswith(("red_", "redyellow_"))]:
    both_na = d["published"].isna() & d[c].isna()
    exact = (d["published"] == d[c])
    within1 = (d["published"] - d[c]).abs() <= 1
    print(f"{c:22s} ours alert {d[c].notna().sum():2d} | exact {int(exact.sum()):2d} | +-1 day {int(within1.sum()):2d} "
          f"| both none {int(both_na.sum()):2d} | agree(exact or both none) {int((exact | both_na).sum())}/{len(d)}")
