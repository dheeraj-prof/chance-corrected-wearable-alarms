"""
As step9, using the start of the alert episode nearest to the event.
"""
import os

import paths  # noqa: F401  (creates the output folders)
import numpy as np
import pandas as pd
from baseline_nightsignal import nightsignal

HERE = os.path.dirname(os.path.abspath(__file__))
P = os.path.join(HERE, "..", "02_Data", "processed")
lab = pd.read_csv(os.path.join(P, "labels_phase2.csv"), parse_dates=["event_date"])


def episodes(rel, gap):
    rel = sorted(rel); eps = []
    for x in rel:
        if eps and x - eps[-1][-1] <= gap + 1:
            eps[-1].append(x)
        else:
            eps.append([x])
    return eps


res = {}
for _, r in lab.iterrows():
    f = os.path.join(P, "nightly_phase2", f"{r['user']}.csv")
    nd = pd.read_csv(f).dropna(subset=["date"]) if os.path.exists(f) else pd.DataFrame(columns=["date", "avg_int"])
    out = nightsignal(nd, fitbit=(r["device_reported"] == "Fitbit"))
    for kind in ["red", "redyellow"]:
        ds = out["red"] + (out["yellow"] if kind == "redyellow" else [])
        rel = [(pd.Timestamp(d) - r["event_date"]).days for d in ds]
        for gap in [0, 1, 2, 3]:
            for lo, hi in [(-21, 7), (-21, 14), (-21, 21)]:
                eps = [e for e in episodes(rel, gap) if any(lo <= x <= hi for x in e)]
                key = f"{kind}_gap{gap}_{lo}_{hi}"
                if eps:
                    best = min(eps, key=lambda e: min(abs(x) for x in e))   # episode nearest the event
                    res.setdefault(key, []).append(best[0])
                else:
                    res.setdefault(key, []).append(np.nan)
pub = lab["published_nightsignal_alert_day"].values
rows = []
for k, v in res.items():
    v = np.array(v, dtype=float)
    exact = (pub == v) | (np.isnan(pub) & np.isnan(v))
    rows.append((k, int(np.sum(~np.isnan(v))), int(np.sum(pub == v)), int(np.sum(np.abs(pub - v) <= 1)), int(exact.sum())))
t = pd.DataFrame(rows, columns=["definition", "ours_alert", "exact_day", "within_1_day", "agree_incl_none"]).sort_values("agree_incl_none", ascending=False)
print("published alerts:", int(np.sum(~np.isnan(pub))), "of", len(pub))
print(t.head(12).to_string(index=False))
