"""
Night-level comparison of Fitbit and Apple/other: samples per night, night-to-night
variability of the deviation from the running median, pre-onset shift and AUROC.
"""
import glob
import json
import os


import paths  # noqa: F401  (creates the output folders)
import numpy as np
import pandas as pd

from step5b_signal_check import auroc

HERE = os.path.dirname(os.path.abspath(__file__))
P = os.path.join(HERE, "..", "02_Data", "processed")
B = os.path.join(HERE, "..", "04_Results", "baselines")
rng = np.random.default_rng(5)

pos = pd.read_csv(os.path.join(P, "labels_phase2.csv"), parse_dates=["event_date"])
dev = {}
for f in glob.glob(os.path.join(B, "phase2", "cusum_*.json")):
    d = json.load(open(f)); dev[d["user"]] = "Fitbit" if d["device"] == "Fitbit" else ("Apple/other" if d["device"] else None)
for _, r in pos.iterrows():
    dev[r["user"]] = "Fitbit" if r["device_reported"] == "Fitbit" else "Apple/other"
ev = dict(zip(pos["user"], pos["event_date"]))

rows = []
for f in glob.glob(os.path.join(P, "nightly_phase2", "*.csv")):
    uid = os.path.basename(f)[:-4]
    nd = pd.read_csv(f).dropna(subset=["date"])
    if len(nd) < 28 or dev.get(uid) is None:
        continue
    nd = nd.sort_values("date")
    v = nd["avg_int"].astype(float).values
    med = np.array([np.median(v[:i]) if i >= 7 else np.nan for i in range(len(v))])   # earlier nights only
    nd["dev"] = v - med
    nd["user"], nd["device"] = uid, dev[uid]
    nd["rel"] = (pd.to_datetime(nd["date"]) - ev[uid]).dt.days if uid in ev else np.nan
    rows.append(nd[["user", "device", "date", "n", "dev", "rel"]])
d = pd.concat(rows)
out = []
for device, g in d.groupby("device"):
    healthy = g[g["rel"].isna()]
    posn = g[g["rel"].between(-7, -1)]
    sd_user = healthy.groupby("user")["dev"].std()
    a = auroc(posn["dev"].dropna(), healthy["dev"].dropna())
    pu, nu = posn["user"].unique(), healthy["user"].unique()
    boots = [auroc(posn.set_index("user").loc[rng.choice(pu, len(pu))]["dev"].dropna(),
                   healthy.set_index("user").loc[rng.choice(nu, min(len(nu), 400))]["dev"].dropna()) for _ in range(300)]
    out.append({"device": device, "participants_no_infection": len(nu), "infected_with_presymptomatic_nights": len(pu),
                "median_samples_per_night": float(healthy["n"].median()),
                "median_within_person_SD_of_deviation_bpm": round(float(sd_user.median()), 2),
                "AUROC_presymptomatic_nights": f"{a:.3f} [{np.percentile(boots,2.5):.3f}, {np.percentile(boots,97.5):.3f}]",
                "mean_deviation_presymptomatic_bpm": round(float(posn["dev"].mean()), 2),
                "mean_deviation_no_infection_bpm": round(float(healthy["dev"].mean()), 2)})
o = pd.DataFrame(out)
o.to_csv(os.path.join(B, "device_mechanism.csv"), index=False)
print(o.T.to_string())
