"""
Evaluation shared by all detectors.

Detection window [event - 14 d, event + 7 d]; false alarms are all alarms in recordings
without infection and alarms more than 28 d from the event in infected recordings;
false-alarm rate per 30 monitored days; participant bootstrap 95% CIs (2000 draws).
paired_vs_chance: per-participant detection versus the hit rate of the same
participant's alarms on fake event dates whose window avoids [event - 21 d, event + 42 d].
"""
import numpy as np
import pandas as pd

WIN_BEFORE, WIN_AFTER, ILL_PAD = 14, 7, 28
rng = np.random.default_rng(7)


def evaluate(alarms, summary, labels, time_col="causal_alarm_time"):
    a = alarms.copy()
    a["t"] = pd.to_datetime(a[time_col], format="mixed", errors="coerce")
    a = a.dropna(subset=["t"])
    lab = labels.merge(summary[["user_rec", "monitored_days"]], on="user_rec")
    lab["event_date"] = pd.to_datetime(lab["event_date"])
    per = []
    for _, r in lab.iterrows():
        mine = a.loc[a["user_rec"] == r["user_rec"], "t"].sort_values()
        row = {"user_rec": r["user_rec"], "group": r["group"].split(" (")[0],
               "monitored_days": r["monitored_days"]}
        if pd.notna(r["event_date"]):
            dt = (mine - r["event_date"]) / pd.Timedelta(days=1)
            inwin = dt[(dt >= -WIN_BEFORE) & (dt <= WIN_AFTER)]
            row["detected"] = len(inwin) > 0
            row["presymptomatic"] = bool((inwin < 0).any())
            row["lead_days"] = -inwin.min() if len(inwin) else np.nan
            fa = mine[(dt.abs() > ILL_PAD)]
            row["n_false"] = len(fa)
            row["fa_days"] = max(r["monitored_days"] - 2 * ILL_PAD, 1)
        else:
            row["n_false"] = len(mine)
            row["fa_days"] = r["monitored_days"]
        per.append(row)
    return pd.DataFrame(per)


def boot_ci(values, stat=np.mean, n=2000):
    v = np.asarray(values, dtype=float)
    v = v[~np.isnan(v)]
    if len(v) == 0:
        return (np.nan, np.nan, np.nan)
    draws = [stat(rng.choice(v, len(v), replace=True)) for _ in range(n)]
    return (stat(v), np.percentile(draws, 2.5), np.percentile(draws, 97.5))


def report(per, usable_users=None, name="method"):
    """Headline numbers with 95% CIs. usable_users: recordings that qualify as usable events."""
    out = {"method": name}
    ev = per[per["group"] == "COVID-19"]
    if usable_users is not None:
        ev = ev[ev["user_rec"].isin(usable_users)]
    out["covid_events"] = len(ev)
    for k, col in [("sensitivity", "detected"), ("presymptomatic_rate", "presymptomatic")]:
        m, lo, hi = boot_ci(ev[col].astype(float))
        out[k] = f"{m:.2f} [{lo:.2f}, {hi:.2f}]"
    m, lo, hi = boot_ci(ev["lead_days"], stat=np.median)
    out["median_lead_days"] = f"{m:.1f} [{lo:.1f}, {hi:.1f}]"
    h = per[(per["group"] == "Healthy") & (per["fa_days"] > 0)]
    rate = 30 * h["n_false"] / h["fa_days"]
    m, lo, hi = boot_ci(rate)
    out["healthy_false_alarms_per_30d"] = f"{m:.2f} [{lo:.2f}, {hi:.2f}]"
    out["healthy_recordings"] = len(h)
    return out


def chance_level(alarms, labels, time_col, usable_users, base_days=28, gap=35):
    """
    Assumption-light chance level. For each usable COVID-19 recording, every
    monitored day that is at least `gap` days away from the true event is used
    as a FAKE event date. Chance = share of fake dates whose detection window
    [fake-14, fake+7] contains an alarm of that same person. It keeps each
    person's own alarm rate, so it is the hit rate expected by luck alone.
    """
    a = alarms.copy()
    a["t"] = pd.to_datetime(a[time_col], format="mixed", errors="coerce")
    per = []
    for _, r in labels[labels["user_rec"].isin(usable_users)].iterrows():
        start = pd.Timestamp(r["hr_first"]) + pd.Timedelta(days=base_days)
        end = pd.Timestamp(r["hr_last"])
        ev = pd.Timestamp(r["event_date"])
        fakes = [d for d in pd.date_range(start + pd.Timedelta(days=WIN_BEFORE), end - pd.Timedelta(days=WIN_AFTER))
                 if abs((d - ev).days) >= gap]
        if not fakes:
            continue
        t = a.loc[a["user_rec"] == r["user_rec"], "t"].dropna().values
        hits = [((t >= np.datetime64(f - pd.Timedelta(days=WIN_BEFORE))) &
                 (t <= np.datetime64(f + pd.Timedelta(days=WIN_AFTER)))).any() for f in fakes]
        per.append(np.mean(hits))
    m, lo, hi = boot_ci(per)
    return f"{m:.2f} [{lo:.2f}, {hi:.2f}]", len(per)


def paired_vs_chance(alarms, labels, time_col, usable_users, base_days=28,
                     excl_before=21, excl_after=42):
    """
    Paired comparison, per usable COVID-19 recording:
      detected_i  = 1 if an alarm falls in [event-14, event+7]
      chance_i    = share of FAKE event dates (from the same person's monitored
                    days) whose window holds an alarm; fake windows must not
                    overlap [event-21, event+42], so post-illness alarms are excluded.
    Returns mean detected, mean chance, mean difference with participant bootstrap CIs.
    """
    a = alarms.copy()
    a["t"] = pd.to_datetime(a[time_col], format="mixed", errors="coerce")
    det, ch = [], []
    for _, r in labels[labels["user_rec"].isin(usable_users)].iterrows():
        ev = pd.Timestamp(r["event_date"])
        start = pd.Timestamp(r["hr_first"]) + pd.Timedelta(days=base_days + WIN_BEFORE)
        end = pd.Timestamp(r["hr_last"]) - pd.Timedelta(days=WIN_AFTER)
        lo_ex, hi_ex = ev - pd.Timedelta(days=excl_before), ev + pd.Timedelta(days=excl_after)
        fakes = [f for f in pd.date_range(start, end)
                 if (f + pd.Timedelta(days=WIN_AFTER) < lo_ex) or (f - pd.Timedelta(days=WIN_BEFORE) > hi_ex)]
        if len(fakes) < 7:
            continue
        t = a.loc[a["user_rec"] == r["user_rec"], "t"].dropna().values
        inwin = lambda c: bool(((t >= np.datetime64(c - pd.Timedelta(days=WIN_BEFORE))) &
                                (t <= np.datetime64(c + pd.Timedelta(days=WIN_AFTER)))).any())
        det.append(float(inwin(ev)))
        ch.append(np.mean([inwin(f) for f in fakes]))
    det, ch = np.array(det), np.array(ch)
    idx = np.arange(len(det))
    boots = [rng.choice(idx, len(idx)) for _ in range(2000)]
    def ci(x):
        b = [x[i].mean() for i in boots]
        return f"{x.mean():.2f} [{np.percentile(b, 2.5):.2f}, {np.percentile(b, 97.5):.2f}]"
    return {"n_paired": len(det), "sens_paired": ci(det), "chance_paired": ci(ch), "difference": ci(det - ch)}
