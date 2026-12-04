"""
Day-level AUROC of an equal-weight fusion of resting-HR, step-decrease and sleep z-scores.
"""
import os


import paths  # noqa: F401  (creates the output folders)
import numpy as np
import pandas as pd

from step5b_signal_check import auroc

HERE = os.path.dirname(os.path.abspath(__file__))
HOURLY = os.path.join(HERE, "..", "02_Data", "processed", "hourly_phase1")
LABELS = os.path.join(HERE, "..", "02_Data", "processed", "labels_phase1.csv")
OUTD = os.path.join(HERE, "..", "04_Results", "pdt")
rng = np.random.default_rng(11)


def causal_z(s, base=28, min_n=14):
    out = pd.Series(np.nan, index=s.index)
    for i in range(len(s)):
        past = s.iloc[max(0, i - base):i].dropna()
        if len(past) >= min_n and not np.isnan(s.iloc[i]):
            out.iloc[i] = (s.iloc[i] - past.mean()) / (past.std() + 1e-6)
    return out


def daily(h):
    day = h.index.normalize()
    good = h["hr_n"].ge(30).groupby(day).sum() >= 12
    d = pd.DataFrame({
        "rhr": h["rhr_mean"].where(h["rhr_n"] >= 10).groupby(day).mean(),
        "steps": h["steps"].groupby(day).sum(),
        "sleep": h["sleep_min"].groupby(day).sum(min_count=1),
    })[good]
    z = pd.DataFrame({"z_rhr": causal_z(d["rhr"]), "z_steps": -causal_z(d["steps"]),
                      "z_sleep": causal_z(d["sleep"]) if d["sleep"].notna().sum() > 14 else np.nan})
    z["fusion"] = z.mean(axis=1, skipna=True).where(z["z_rhr"].notna())
    return z


def main():
    lab = pd.read_csv(LABELS, parse_dates=["event_date"])
    frames = []
    for rec in lab["user_rec"]:
        h = pd.read_csv(os.path.join(HOURLY, f"{rec}.csv"), parse_dates=["hour"], index_col="hour")
        z = daily(h).reset_index().rename(columns={"hour": "day", "index": "day"})
        z.insert(0, "user_rec", rec); frames.append(z)
    d = pd.concat(frames)
    d.to_csv(os.path.join(OUTD, "fusion_daily.csv"), index=False)
    d = d.merge(lab[["user_rec", "group", "event_date", "data_covers_event", "good_days_before_event"]], on="user_rec")
    d["rel"] = (pd.to_datetime(d["day"]) - d["event_date"]).dt.days
    usable = (d["group"] == "COVID-19") & d["data_covers_event"].eq(True) & (d["good_days_before_event"] >= 21)
    log = pd.read_csv(os.path.join(OUTD, "signal_variants_log.csv"))
    new = []
    for window, lo, hi in [("event-7..+3", -7, 3), ("pre-symptomatic -7..-1", -7, -1)]:
        pos, neg = d[usable & d["rel"].between(lo, hi)], d[d["group"] == "Healthy"]
        for col, label in [("z_steps", "steps-drop z"), ("fusion", "V4 fusion (RHR+steps+sleep)")]:
            a = auroc(pos[col], neg[col])
            pu, nu = pos["user_rec"].unique(), neg["user_rec"].unique()
            boots = [auroc(pos.set_index("user_rec").loc[rng.choice(pu, len(pu))][col],
                           neg.set_index("user_rec").loc[rng.choice(nu, len(nu))][col]) for _ in range(500)]
            new.append({"window": window, "score": label, "auroc": round(a, 3),
                        "ci_low": round(np.percentile(boots, 2.5), 3), "ci_high": round(np.percentile(boots, 97.5), 3)})
    log = pd.concat([log, pd.DataFrame(new)]).drop_duplicates(["window", "score"], keep="last")
    log.to_csv(os.path.join(OUTD, "signal_variants_log.csv"), index=False)
    print(log.sort_values(["window", "auroc"], ascending=[True, False]).to_string(index=False))


if __name__ == "__main__":
    main()
