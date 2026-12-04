"""
Nightly step-free resting heart rate (00:00-06:59) per participant, as used by NightSignal.
Usage: python step8_nightly_pass.py {1|2}. Output: 02_Data/processed/nightly_phase{1,2}/.
Resumable, two worker processes.
"""
import os

import paths  # noqa: F401  (creates the output folders)
import sys
import time
import zipfile
from multiprocessing import Pool

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(HERE, "..", "02_Data", "raw")
PROC = os.path.join(HERE, "..", "02_Data", "processed")
BUDGET_S = 150
PHASE = sys.argv[1] if len(sys.argv) > 1 else "2"
OUT = os.path.join(PROC, f"nightly_phase{PHASE}")
ZIP_PATH = os.path.join(RAW, "COVID-19-Wearables.zip" if PHASE == "1" else "COVID-19-Phase2-Wearables.zip")


def nightly(values, times):
    """values: HR samples kept for NightSignal; times: their timestamps."""
    d = pd.DataFrame({"t": times, "hr": values}).dropna()
    d = d[d["t"].dt.hour < 7]
    if d.empty:
        return pd.DataFrame(columns=["date", "avg_int", "avg", "n"])
    d["date"] = d["t"].dt.strftime("%Y-%m-%d")
    d["hr_int"] = d["hr"].astype(float).astype(int)
    g = d.groupby("date")
    out = pd.DataFrame({"avg_int": (g["hr_int"].sum() // g["hr_int"].count()).astype(int),
                        "avg": g["hr"].mean().round(2), "n": g["hr"].count()}).reset_index()
    return out


def fitbit_like(hr_df, st_df, hr_col="heartrate"):
    """Fitbit: minute HR (mean of samples in the minute) where minute steps == 0 or absent."""
    t = pd.to_datetime(hr_df["datetime"], errors="coerce")
    hr = pd.Series(pd.to_numeric(hr_df[hr_col], errors="coerce").values, index=t)
    hr = hr[hr.index.notna()].groupby(hr.index.floor("min")).mean()
    ts = pd.to_datetime(st_df["datetime"], errors="coerce").dt.floor("min")
    moving = set(ts[pd.to_numeric(st_df["steps"], errors="coerce").fillna(0).values > 0].dropna())
    keep = ~hr.index.isin(list(moving))
    return nightly(hr.values[keep], hr.index[keep])


def apple_like(hr_df, st_df):
    """Apple Watch: HR samples whose minute is not covered by any step interval."""
    t = pd.to_datetime(hr_df["datetime"], errors="coerce")
    v = pd.to_numeric(hr_df["heartrate"], errors="coerce").values
    s = pd.to_datetime(st_df["start_datetime"], errors="coerce").dt.floor("min")
    e = pd.to_datetime(st_df["end_datetime"], errors="coerce").dt.floor("min").fillna(s)
    ok = s.notna() & e.notna() & (e >= s)
    s, e = s[ok].values, e[ok].values
    n = np.clip(((e - s) / np.timedelta64(1, "m")).astype(int) + 1, 1, 24 * 60)
    covered = np.unique(np.repeat(s, n) + np.concatenate([np.arange(k) for k in n]).astype("timedelta64[m]")) \
        if len(s) else np.array([], dtype="datetime64[ns]")
    tm = t.dt.floor("min").values
    keep = ~np.isin(tm, covered) & ~pd.isna(tm)
    return nightly(v[keep], pd.DatetimeIndex(t.values[keep]))


def process(item):
    pid, names = item
    try:
        zf = zipfile.ZipFile(ZIP_PATH)
        if PHASE == "1":
            hr = pd.read_csv(zf.open(names["hr"]), usecols=["datetime", "heartrate"])
            st = pd.read_csv(zf.open(names["steps"]), usecols=["datetime", "steps"])
            out = fitbit_like(hr, st)
        else:
            hr = pd.read_csv(zf.open(names["hr"]))
            st = pd.read_csv(zf.open(names["steps"]))
            out = apple_like(hr, st) if "start_datetime" in st.columns else fitbit_like(hr, st)
    except Exception as e:
        out = pd.DataFrame({"date": [None], "avg_int": [None], "avg": [None], "n": [0],
                            "error": [str(e)[:80]]})
    out.to_csv(os.path.join(OUT, f"{pid}.csv"), index=False)
    return pid


def items():
    zf = zipfile.ZipFile(ZIP_PATH)
    res = {}
    for n in zf.namelist():
        if PHASE == "1":
            b = os.path.basename(n)
            for kind, suf in (("hr", "_hr.csv"), ("steps", "_steps.csv")):
                if b.endswith(suf) and "longterm" not in b:
                    res.setdefault(b[: -len(suf)], {})[kind] = n
        else:
            p = n.split("/")
            if len(p) == 3 and p[0] == "COVID-19-Phase2-Wearables":
                if p[2].endswith("_HR.csv"):
                    res.setdefault(p[1], {})["hr"] = n
                elif p[2].endswith("_ST.csv"):
                    res.setdefault(p[1], {})["steps"] = n
    return {k: v for k, v in res.items() if "hr" in v and "steps" in v}


def main():
    os.makedirs(OUT, exist_ok=True)
    its = items()
    done = {f[:-4] for f in os.listdir(OUT)}
    todo = [(k, v) for k, v in sorted(its.items()) if k not in done]
    t0 = time.time()
    with Pool(2) as pool:
        for _ in pool.imap_unordered(process, todo):
            if time.time() - t0 > BUDGET_S:
                pool.terminate(); break
    print(f"phase {PHASE}: remaining {len(its) - len({f[:-4] for f in os.listdir(OUT)})} of {len(its)}")


if __name__ == "__main__":
    main()
