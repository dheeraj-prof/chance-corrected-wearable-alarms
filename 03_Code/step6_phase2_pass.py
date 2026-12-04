"""
Single pass over all Phase 2 participants: hourly tables and CuSum alarms.
Fitbit: minute steps; HealthKit devices: interval steps spread evenly over their minutes.
Outputs: 02_Data/processed/hourly_phase2/, 04_Results/baselines/phase2/cusum_<ID>.json.
Resumable, two worker processes.
"""
import json
import os

import paths  # noqa: F401  (creates the output folders)
import sys
import time
import zipfile
from multiprocessing import Pool

import numpy as np
import pandas as pd

from baseline_cusum import run_detector

HERE = os.path.dirname(os.path.abspath(__file__))
ZIP_PATH = os.path.join(HERE, "..", "02_Data", "raw", "COVID-19-Phase2-Wearables.zip")
LAB2 = os.path.join(HERE, "..", "02_Data", "processed", "labels_phase2.csv")
HOUR_DIR = os.path.join(HERE, "..", "02_Data", "processed", "hourly_phase2")
CUS_DIR = os.path.join(HERE, "..", "04_Results", "baselines", "phase2")
ROOT = "COVID-19-Phase2-Wearables"
BUDGET_S = 150
REST_MIN = 10


def minute_hr(df):
    t = pd.to_datetime(df["datetime"], errors="coerce").dt.floor("min")
    v = pd.to_numeric(df["heartrate"], errors="coerce").values   # some files hold text values
    s = pd.Series(v, index=pd.DatetimeIndex(t)).dropna()
    return s[s.index.notna()].groupby(level=0).median()


def minute_steps_fitbit(df):
    t = pd.to_datetime(df["datetime"], errors="coerce").dt.floor("min")
    s = pd.Series(df["steps"].values, index=pd.DatetimeIndex(t)).dropna()
    return s[s.index.notna()].groupby(level=0).sum()


def minute_steps_intervals(df):
    s = pd.to_datetime(df["start_datetime"], errors="coerce").dt.floor("min")
    e = pd.to_datetime(df["end_datetime"], errors="coerce").dt.floor("min")
    e = e.fillna(s)                                  # some apps give no end time: 1-minute interval
    v_all = pd.to_numeric(df["steps"], errors="coerce")
    ok = s.notna() & e.notna() & (e >= s) & v_all.notna()
    if not ok.any():
        return pd.Series(dtype=float, index=pd.DatetimeIndex([]))
    s, e, v = s[ok].values, e[ok].values, v_all[ok].values.astype(float)
    n = ((e - s) / np.timedelta64(1, "m")).astype(int) + 1
    n = np.clip(n, 1, 24 * 60)                       # guard against broken long intervals
    rep_t = np.repeat(s, n) + np.concatenate([np.arange(k) for k in n]).astype("timedelta64[m]")
    rep_v = np.repeat(v / n, n)
    return pd.Series(rep_v, index=pd.DatetimeIndex(rep_t)).groupby(level=0).sum()


def hourly_table(hr, st):
    grid = pd.date_range(hr.index.min(), hr.index.max(), freq="min")
    m = pd.DataFrame(index=grid)
    m["hr"] = hr.reindex(grid)
    m["steps"] = st.reindex(grid)
    moving = m["steps"].fillna(0).gt(0).astype(int)
    not_rest = moving.rolling(REST_MIN + 1, min_periods=1).max().astype(bool)
    m["rhr"] = m["hr"].where(~not_rest & m["steps"].notna())
    h = m.resample("h").agg({"hr": ["mean", "count"], "steps": "sum", "rhr": ["mean", "count"]})
    h.columns = ["hr_mean", "hr_n", "steps", "rhr_mean", "rhr_n"]
    h["sleep_min"] = np.nan
    h.index.name = "hour"
    return h.round(2)


def process(pid):
    try:
        return _process(pid)
    except Exception as e:                     # record the problem, keep going
        with open(os.path.join(CUS_DIR, f"cusum_{pid}.json"), "w") as f:
            json.dump({"user": pid, "device": None, "monitored_days": 0, "alarms": [],
                       "note": f"error: {e}"}, f)
        return pid


def _process(pid):
    zf = zipfile.ZipFile(ZIP_PATH)
    names = [n for n in zf.namelist() if n.startswith(f"{ROOT}/{pid}/")]
    hr_n = [n for n in names if n.endswith("_HR.csv")]
    st_n = [n for n in names if n.endswith("_ST.csv")]
    out = {"user": pid, "device": None, "monitored_days": 0, "alarms": [], "note": ""}
    if not hr_n or not st_n:
        out["note"] = "missing file"
    else:
        hdf = pd.read_csv(zf.open(hr_n[0]))
        sdf = pd.read_csv(zf.open(st_n[0]))
        out["device"] = "Fitbit" if "Fitbit_HR" in hr_n[0] and "NonFitbit" not in hr_n[0] \
            else str(hdf["device"].mode().iat[0]) if "device" in hdf else "unknown"
        hr = minute_hr(hdf)
        st = minute_steps_intervals(sdf) if "start_datetime" in sdf.columns else minute_steps_fitbit(sdf)
        if len(hr) < 60 * 24 * 7:
            out["note"] = "less than a week of HR"
        else:
            hourly_table(hr, st).to_csv(os.path.join(HOUR_DIR, f"{pid}.csv"))
            h, alarms = run_detector(hr, st)
            out["monitored_days"] = 0 if h is None else int(h.index.normalize().nunique())
            out["alarms"] = [{k: (str(v) if isinstance(v, pd.Timestamp) or v is pd.NaT else v)
                              for k, v in a.items()} for a in alarms]
    with open(os.path.join(CUS_DIR, f"cusum_{pid}.json"), "w") as f:
        json.dump(out, f, default=str)
    return pid


def main():
    os.makedirs(HOUR_DIR, exist_ok=True); os.makedirs(CUS_DIR, exist_ok=True)
    zf = zipfile.ZipFile(ZIP_PATH)
    ids = sorted({n.split("/")[1] for n in zf.namelist() if n.startswith(ROOT + "/") and n.count("/") == 2})
    pos = pd.read_csv(LAB2)["user"].tolist()
    rest = [i for i in ids if i not in set(pos)]
    np.random.default_rng(2026).shuffle(rest)
    order = [i for i in pos if i in set(ids)] + rest
    done = set()
    for f in os.listdir(CUS_DIR):                 # files that ended in an error are redone
        if f.startswith("cusum_") and not json.load(open(os.path.join(CUS_DIR, f)))["note"].startswith("error"):
            done.add(f[6:-5])
    todo = [i for i in order if i not in done]
    t0 = time.time()
    with Pool(2) as pool:
        it = pool.imap_unordered(process, todo)
        try:
            for _ in it:
                if time.time() - t0 > BUDGET_S:
                    pool.terminate(); break
        except Exception as e:
            print("error:", e)
    done = {f[6:-5] for f in os.listdir(CUS_DIR) if f.startswith("cusum_")}
    print(f"done {len(done)} / {len(order)}; positives done {len(set(pos) & done)}/84; remaining: {len(order) - len(done)}")


if __name__ == "__main__":
    main()
