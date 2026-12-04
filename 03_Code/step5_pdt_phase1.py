"""
Run the personal heart-rate model on Phase 1 for a grid of alpha values.
Usage: python step5_pdt_phase1.py [full|nosleep|nosteps|night]. Resumable.
"""
import os

import paths  # noqa: F401  (creates the output folders)
import sys
import time

import pandas as pd

from evaluate import evaluate, report
from pdt import run_pdt

HERE = os.path.dirname(os.path.abspath(__file__))
HOURLY = os.path.join(HERE, "..", "02_Data", "processed", "hourly_phase1")
LABELS = os.path.join(HERE, "..", "02_Data", "processed", "labels_phase1.csv")
ALPHAS = [0.005, 0.01, 0.02, 0.04, 0.08]
VARIANTS = {"full": {}, "nosleep": {"use_sleep": False}, "nosteps": {"use_steps": False},
            "night": {"night_only": True}}


def main():
    variant = sys.argv[1] if len(sys.argv) > 1 else "full"
    out_dir = os.path.join(HERE, "..", "04_Results", "pdt", variant)
    os.makedirs(out_dir, exist_ok=True)
    lab = pd.read_csv(LABELS)
    usable = lab[(lab["data_covers_event"] == True) & (lab["good_days_before_event"] >= 21)]["user_rec"]
    t0 = time.time()
    for a in ALPHAS:
        sum_csv = os.path.join(out_dir, f"summary_a{a}.csv")
        alm_csv = os.path.join(out_dir, f"alarms_a{a}.csv")
        done = set(pd.read_csv(sum_csv)["user_rec"]) if os.path.exists(sum_csv) else set()
        for rec in lab["user_rec"]:
            if rec in done:
                continue
            if time.time() - t0 > 150:
                print("time budget reached; run again"); return
            h = pd.read_csv(os.path.join(HOURLY, f"{rec}.csv"), parse_dates=["hour"], index_col="hour")
            daily, alarms = run_pdt(h, alpha=a, **VARIANTS[variant])
            md = 0 if daily is None else len(daily)
            pd.DataFrame([{"user_rec": rec, "monitored_days": md, "n_alarms": len(alarms)}]).to_csv(
                sum_csv, mode="a", index=False, header=not os.path.exists(sum_csv))
            if alarms:
                df = pd.DataFrame(alarms); df.insert(0, "user_rec", rec)
                df.to_csv(alm_csv, mode="a", index=False, header=not os.path.exists(alm_csv))
            elif not os.path.exists(alm_csv):
                pd.DataFrame(columns=["user_rec", "alarm_time"]).to_csv(alm_csv, index=False)
    rows = []
    for a in ALPHAS:
        per = evaluate(pd.read_csv(os.path.join(out_dir, f"alarms_a{a}.csv")),
                       pd.read_csv(os.path.join(out_dir, f"summary_a{a}.csv")), lab, time_col="alarm_time")
        rows.append(report(per, usable, f"PDT-{variant} alpha={a}"))
    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(out_dir, "headline.csv"), index=False)
    print(res.to_string())


if __name__ == "__main__":
    main()
