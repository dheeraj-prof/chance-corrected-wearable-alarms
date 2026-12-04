"""
Phase 1 hourly tables per recording: mean HR, HR minutes, steps, resting HR (no steps in
the current and previous 11 minutes), resting minutes, sleep minutes.
Output: 02_Data/processed/hourly_phase1/<recording>.csv. Resumable.
"""
import os

import paths  # noqa: F401  (creates the output folders)
import time
import zipfile

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ZIP_PATH = os.path.join(HERE, "..", "02_Data", "raw", "COVID-19-Wearables.zip")
OUT_DIR = os.path.join(HERE, "..", "02_Data", "processed", "hourly_phase1")
TIME_BUDGET_S = 150
REST_WINDOW_MIN = 12


def minute_series(zf, name, col):
    """Read one CSV from the zip and return a per-minute series (mean if repeated)."""
    df = pd.read_csv(zf.open(name), usecols=["datetime", col])
    df["datetime"] = pd.to_datetime(df["datetime"]).dt.floor("min")
    return df.groupby("datetime")[col].mean()


def sleep_minutes(zf, name):
    """Turn sleep stage segments into a per-minute 0/1 'asleep' series."""
    s = pd.read_csv(zf.open(name))
    s["start"] = pd.to_datetime(s["datetime"])
    s = s[s["stage"].astype(str).str.lower() != "wake"]
    pieces = []
    for start, dur in zip(s["start"], s["stage_duration"]):
        n = int(dur // 60)
        if n > 0:
            pieces.append(pd.date_range(start.floor("min"), periods=n, freq="min"))
    if not pieces:
        return pd.Series(dtype=float)
    idx = pieces[0].append(pieces[1:]).unique()
    return pd.Series(1.0, index=idx)


def build(zf, rec, names):
    hr = minute_series(zf, names[f"{rec}_hr"], "heartrate")
    st = minute_series(zf, names[f"{rec}_steps"], "steps")
    # Full minute grid from first to last HR minute
    grid = pd.date_range(hr.index.min(), hr.index.max(), freq="min")
    m = pd.DataFrame(index=grid)
    m["hr"] = hr.reindex(grid)
    m["steps"] = st.reindex(grid)
    # Resting minute: steps known and zero for the last 12 minutes
    no_steps = m["steps"].fillna(np.inf).eq(0).astype(int)
    m["rest"] = no_steps.rolling(REST_WINDOW_MIN, min_periods=REST_WINDOW_MIN).sum().eq(REST_WINDOW_MIN)
    m["rhr"] = m["hr"].where(m["rest"])
    if f"{rec}_sleep" in names:
        sl = sleep_minutes(zf, names[f"{rec}_sleep"])
        m["sleep"] = sl.reindex(grid).fillna(0.0)
    else:
        m["sleep"] = np.nan
    h = m.resample("h").agg({"hr": ["mean", "count"], "steps": "sum",
                              "rhr": ["mean", "count"], "sleep": "sum"})
    h.columns = ["hr_mean", "hr_n", "steps", "rhr_mean", "rhr_n", "sleep_min"]
    if f"{rec}_sleep" not in names:
        h["sleep_min"] = np.nan
    h.index.name = "hour"
    return h.round(2)


def main():
    start = time.time()
    os.makedirs(OUT_DIR, exist_ok=True)
    zf = zipfile.ZipFile(ZIP_PATH)
    names = {}
    for n in zf.namelist():
        b = os.path.basename(n)[:-4]
        if b.endswith(("_hr", "_steps", "_sleep")):
            names[b] = n
    recs = sorted({k.rsplit("_", 1)[0] for k in names if k.endswith("_hr")})
    todo = [r for r in recs if not os.path.exists(os.path.join(OUT_DIR, f"{r}.csv"))]
    print(f"{len(recs)} recordings, {len(todo)} to do")
    for r in todo:
        if time.time() - start > TIME_BUDGET_S:
            break
        build(zf, r, names).to_csv(os.path.join(OUT_DIR, f"{r}.csv"))
    left = len([r for r in recs if not os.path.exists(os.path.join(OUT_DIR, f"{r}.csv"))])
    print(f"remaining: {left}")


if __name__ == "__main__":
    main()
