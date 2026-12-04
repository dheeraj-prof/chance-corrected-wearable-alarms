"""
Evaluate the Phase 1 CuSum alarms (published and causal alarm times).
"""
import os

import paths  # noqa: F401  (creates the output folders)
import pandas as pd
from evaluate import evaluate, report

HERE = os.path.dirname(os.path.abspath(__file__))
B = os.path.join(HERE, "..", "04_Results", "baselines")
lab = pd.read_csv(os.path.join(HERE, "..", "02_Data", "processed", "labels_phase1.csv"))
alarms = pd.read_csv(os.path.join(B, "cusum_phase1_alarms.csv"))
summary = pd.read_csv(os.path.join(B, "cusum_phase1_summary.csv"))
usable = lab[(lab["data_covers_event"] == True) & (lab["good_days_before_event"] >= 21)]["user_rec"]

rows = []
for col, name in [("alarm_time", "CuSum (published alarm time)"),
                  ("causal_alarm_time", "CuSum (causal confirmation time)")]:
    per = evaluate(alarms, summary, lab, time_col=col)
    per.to_csv(os.path.join(B, f"eval_per_recording_{col}.csv"), index=False)
    rows.append(report(per, usable, name))
res = pd.DataFrame(rows)
res.to_csv(os.path.join(B, "cusum_phase1_headline.csv"), index=False)
print(res.T.to_string())
