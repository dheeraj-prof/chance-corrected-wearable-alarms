"""
Run the CuSum port on all Phase 1 recordings and compare alarm rates with Supp. Table 29.
Output: 04_Results/baselines/cusum_phase1_{alarms,summary}.csv. Resumable.
"""
import os

import paths  # noqa: F401  (creates the output folders)
import time
import zipfile

import pandas as pd

from baseline_cusum import run_detector

HERE = os.path.dirname(os.path.abspath(__file__))
ZIP_PATH = os.path.join(HERE, "..", "02_Data", "raw", "COVID-19-Wearables.zip")
LABELS = os.path.join(HERE, "..", "02_Data", "processed", "labels_phase1.csv")
OUT = os.path.join(HERE, "..", "04_Results", "baselines")
SUM_CSV = os.path.join(OUT, "cusum_phase1_summary.csv")
ALM_CSV = os.path.join(OUT, "cusum_phase1_alarms.csv")


def per_minute(zf, name, col):
    d = pd.read_csv(zf.open(name), usecols=["datetime", col])
    d["datetime"] = pd.to_datetime(d["datetime"]).dt.floor("min")
    return d.groupby("datetime")[col].median()


def main():
    t0 = time.time()
    lab = pd.read_csv(LABELS)
    zf = zipfile.ZipFile(ZIP_PATH)
    done = set(pd.read_csv(SUM_CSV)["user_rec"]) if os.path.exists(SUM_CSV) else set()
    for _, r in lab.iterrows():
        rec = r["user_rec"]
        if rec in done:
            continue
        if time.time() - t0 > 150:
            break
        hr = per_minute(zf, f"COVID-19-Wearables/{rec}_hr.csv", "heartrate")
        st = per_minute(zf, f"COVID-19-Wearables/{rec}_steps.csv", "steps")
        h, alarms = run_detector(hr, st)
        monitored_days = 0 if h is None else h.index.normalize().nunique()  # days with >= 2 scored hours
        row = {"user_rec": rec, "group": r["group"], "monitored_days": monitored_days,
               "n_alarms": len(alarms),
               "alarms_per_30d": 30 * len(alarms) / monitored_days if monitored_days else None,
               "published_alarms_per_30d": r["published_cusum_alarms_per_30d"]}
        pd.DataFrame([row]).to_csv(SUM_CSV, mode="a", index=False, header=not os.path.exists(SUM_CSV))
        if alarms:
            a = pd.DataFrame(alarms); a.insert(0, "user_rec", rec)
            a.to_csv(ALM_CSV, mode="a", index=False, header=not os.path.exists(ALM_CSV))
    s = pd.read_csv(SUM_CSV)
    print(f"done {len(s)}/{len(lab)}")


if __name__ == "__main__":
    main()
