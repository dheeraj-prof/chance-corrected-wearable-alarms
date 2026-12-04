"""
Phase 1 data quality per recording (days of data, minutes of HR per day, days with
>= 16 h of HR). Output: 04_Results/step1a_quality_phase1.csv. Resumable.
"""
import os

import paths  # noqa: F401  (creates the output folders)
import time
import zipfile

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ZIP_PATH = os.path.join(HERE, "..", "02_Data", "raw", "COVID-19-Wearables.zip")
OUT_CSV = os.path.join(HERE, "..", "04_Results", "step1a_quality_phase1.csv")
TIME_BUDGET_S = 150          # stop politely before the time limit of one run
GOOD_DAY_MINUTES = 16 * 60   # a "good day" has at least 16 h of heart-rate minutes


def summarise(zf, user, files):
    """Return a dict of quality numbers for one participant."""
    row = {"user": user, "has_sleep": f"{user}_sleep" in files}
    # Heart rate: read only the time column, round to minutes, count unique minutes
    hr = pd.read_csv(zf.open(files[f"{user}_hr"]), usecols=["datetime"])
    t = pd.to_datetime(hr["datetime"]).dt.floor("min").drop_duplicates()
    per_day = t.dt.date.value_counts()
    row.update(
        hr_first=str(t.min().date()),
        hr_last=str(t.max().date()),
        hr_span_days=(t.max() - t.min()).days + 1,
        hr_days_with_data=int(per_day.size),
        hr_good_days=int((per_day >= GOOD_DAY_MINUTES).sum()),
        hr_median_minutes_per_day=float(per_day.median()),
    )
    # Steps: number of days present
    if f"{user}_steps" in files:
        st = pd.read_csv(zf.open(files[f"{user}_steps"]), usecols=["datetime"])
        row["steps_days"] = int(pd.to_datetime(st["datetime"]).dt.date.nunique())
    return row


def main():
    start = time.time()
    zf = zipfile.ZipFile(ZIP_PATH)
    # Map "USER_kind" -> full name inside the zip (only hr, steps, sleep files)
    files = {}
    for name in zf.namelist():
        base = os.path.basename(name)[:-4]
        for kind in ("_hr", "_steps", "_sleep"):
            if base.endswith(kind):
                files[base] = name
    users = sorted({k.rsplit("_", 1)[0] for k in files if k.endswith("_hr")})

    done = set()
    if os.path.exists(OUT_CSV):
        done = set(pd.read_csv(OUT_CSV)["user"])
    todo = [u for u in users if u not in done]
    print(f"{len(users)} participants, {len(done)} done, {len(todo)} to do")

    for user in todo:
        if time.time() - start > TIME_BUDGET_S:
            print("time budget reached; rerun to continue")
            break
        row = summarise(zf, user, files)
        pd.DataFrame([row]).to_csv(OUT_CSV, mode="a", index=False,
                                   header=not os.path.exists(OUT_CSV))
    left = len(users) - len(set(pd.read_csv(OUT_CSV)["user"]))
    print(f"remaining: {left}")


if __name__ == "__main__":
    main()
