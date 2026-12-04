"""
Paired detection-versus-chance comparison for CuSum.
"""
import os

import paths  # noqa: F401  (creates the output folders)
import pandas as pd
from evaluate import paired_vs_chance
from step7_eval_cusum_both import phase2_tables, B, P

lab1 = pd.read_csv(os.path.join(P, "labels_phase1.csv"))
alm1 = pd.read_csv(os.path.join(B, "cusum_phase1_alarms.csv"))
use1 = lab1[(lab1["data_covers_event"] == True) & (lab1["good_days_before_event"] >= 21)]["user_rec"]
alm2, sum2, lab2, use2 = phase2_tables()
rows = []
for name, a, l, u in [("Phase 1", alm1, lab1, use1), ("Phase 2 all", alm2, lab2, use2),
                      ("Phase 2 Fitbit", alm2, lab2[lab2.device.eq("Fitbit")], use2),
                      ("Phase 2 Apple/other", alm2, lab2[~lab2.device.eq("Fitbit")], use2)]:
    r = paired_vs_chance(a, l, "causal_alarm_time", u); r["set"] = name; rows.append(r)
res = pd.DataFrame(rows)[["set", "n_paired", "sens_paired", "chance_paired", "difference"]]
res.to_csv(os.path.join(B, "cusum_paired_chance.csv"), index=False)
print(res.to_string(index=False))
