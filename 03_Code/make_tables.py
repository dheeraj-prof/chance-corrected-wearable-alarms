"""
Build Tables II-IV of the paper (CSV and LaTeX) from the saved result files.
"""
import glob
import json
import os


import paths  # noqa: F401  (creates the output folders)
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
B = os.path.join(HERE, "..", "04_Results", "baselines")
PD = os.path.join(HERE, "..", "04_Results", "pdt")
P = os.path.join(HERE, "..", "02_Data", "processed")
T = os.path.join(HERE, "..", "04_Results", "tables")


def latex(df, caption, label, wide=False):
    cols = "l" + "c" * (len(df.columns) - 1)
    env, width = ("table*", "\\textwidth") if wide else ("table", "\\columnwidth")
    def esc(v):
        v = str(v).replace("%", "\\%").replace("_", " ")
        return v.replace(">=", "$\\geq$").replace("<", "$<$").replace(">", "$>$")
    body = " \\\\\n".join(" & ".join(esc(v) for v in r) for r in df.values)
    head = " & ".join(df.columns)
    return (f"\\begin{{{env}}}[t]\n\\centering\n\\caption{{{caption}}}\n\\label{{{label}}}\n"
            f"\\resizebox{{{width}}}{{!}}{{%\n\\begin{{tabular}}{{{cols}}}\n\\hline\n{head} \\\\\n\\hline\n{body} \\\\\n\\hline\n\\end{{tabular}}}}\n\\end{{{env}}}\n")


# ---- Table II (paper): cohorts ----
l1 = pd.read_csv(os.path.join(P, "labels_phase1.csv"))
use1 = l1[(l1["data_covers_event"] == True) & (l1["good_days_before_event"] >= 21)]
l2 = pd.read_csv(os.path.join(P, "labels_phase2.csv"))
use2 = l2[(l2["data_covers_event"] == True) & (l2["good_days_before_event"] >= 21)]
js = [json.load(open(f)) for f in glob.glob(os.path.join(B, "phase2", "cusum_*.json"))]
mon = [j for j in js if j["monitored_days"] > 0]
nights = sum(1 for f in glob.glob(os.path.join(P, "nightly_phase2", "*.csv"))
             if len(pd.read_csv(f).dropna(subset=["date"])) >= 28)
t1 = pd.DataFrame([
    ["Source study", "Mishra et al. 2020", "Alavi et al. 2022"],
    ["Participants (recordings)", f"{l1['participant'].nunique()} ({len(l1)})", f"{len(js)}"],
    ["Devices", "Fitbit", f"Fitbit / Apple Watch and other"],
    ["Heart-rate sampling", "about every 5-15 s (Fitbit)", "Fitbit: 5-15 s; Apple Watch: every few min"],
    ["COVID-19 positive", f"{(l1['group']=='COVID-19').sum()}", f"{len(l2)} ({(l2['device_reported']=='Fitbit').sum()} Fitbit, {(l2['device_reported']!='Fitbit').sum()} Apple)"],
    ["  usable events (>=21 baseline days, data cover onset)", f"{(use1['group']=='COVID-19').sum()}", f"{len(use2)}"],
    ["Other illness", f"{l1['group'].str.startswith('Other').sum()}", "not labelled"],
    ["Comparison group", f"{(l1['group']=='Healthy').sum()} healthy", f"no reported infection"],
    ["Monitored by CuSum (>28 days)", f"{len(l1)}", f"{len(mon)} ({sum(1 for j in mon if j['device']=='Fitbit')} Fitbit)"],
    ["With >=28 nights (NightSignal)", "-", f"{nights}"],
    ["Median days of data per person", f"{int(l1['hr_good_days'].median())} good days", f"{int(pd.Series([j['monitored_days'] for j in mon]).median())} monitored days"],
], columns=["Item", "Phase 1", "Phase 2"])

# ---- Table III (paper): detectors at original settings ----
cus = pd.read_csv(os.path.join(B, "cusum_paired_chance.csv"))
cush = pd.read_csv(os.path.join(B, "cusum_headline_both.csv"))
ns = pd.read_csv(os.path.join(B, "nightsignal_curve.csv"))
rows = []
for set_name, head_name in [("Phase 2 all", "CuSum causal | Phase 2 (all devices)"),
                            ("Phase 2 Fitbit", "CuSum causal | Phase 2 Fitbit"),
                            ("Phase 2 Apple/other", "CuSum causal | Phase 2 Apple/other")]:
    c = cus[cus["set"] == set_name].iloc[0]; h = cush[cush["method"] == head_name].iloc[0]
    rows.append(["CuSum", set_name.replace("Phase 2 ", ""), c["n_paired"], c["sens_paired"], c["chance_paired"],
                 c["difference"], h["median_lead_days"], h["healthy_false_alarms_per_30d"]])
for sub in ["all", "Fitbit", "Apple/other"]:
    r = ns[(ns["phase"] == 2) & (ns["subset"] == sub) & (ns["threshold"] == 4)].iloc[0]
    rows.append(["NightSignal", sub, r["n_paired"], r["sens_paired"], r["chance_paired"], r["difference"],
                 r["median_lead_days"], r["healthy_false_alarms_per_30d"]])
t2 = pd.DataFrame(rows, columns=["Detector", "Devices", "n", "Detected", "Chance", "Detected - chance",
                                 "Median lead (d)", "False alarms /30 d"])

# ---- Table IV (paper): Phase 1 signal variants ----
sv = pd.read_csv(os.path.join(PD, "signal_variants_log.csv"))
sv["AUROC [95% CI]"] = sv.apply(lambda r: f"{r['auroc']:.3f} [{r['ci_low']:.3f}, {r['ci_high']:.3f}]", axis=1)
t3 = sv.pivot(index="score", columns="window", values="AUROC [95% CI]").reset_index()
t3.columns.name = None
t3 = t3.rename(columns={"score": "Daily score"})

os.makedirs(T, exist_ok=True)
for df, name, cap, lab, wide in [
        (t1, "table1_cohorts", "Cohorts used in this study", "tab:cohorts", True),
        (t2, "table2_detectors_vs_chance", "Detectors at their original settings on Phase 2, compared with chance (paired, 95\\% bootstrap CI)", "tab:main", True),
        (t3, "table3_signal_variants_phase1", "Phase 1 day-level separability of every daily score tried (AUROC, 95\\% CI)", "tab:signal", False)]:
    df.to_csv(os.path.join(T, name + ".csv"), index=False)
    open(os.path.join(T, name + ".tex"), "w").write(latex(df, cap, lab, wide))
    print(f"\n{name}\n", df.to_string(index=False))
