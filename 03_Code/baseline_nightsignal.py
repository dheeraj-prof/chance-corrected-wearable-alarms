"""
NightSignal alert rule of Alavi et al. (2022), ported from nightsignal.py
(github.com/StanfordBioinformatics/wearable-infection), configuration MedianOfAvgs.

Input: nightly integer mean of step-free heart rate, 00:00-06:59.
Single missing nights are imputed from neighbours. m_n = median of nights 1..n.
Red alert on night n if v_{n-1} >= m_{n-1} + red and v_n >= m_n + red (default red = 4);
yellow alert likewise with the yellow threshold (default 3) when not red.
"""
import statistics

import pandas as pd


def impute(avgs, fitbit=True):
    keys = sorted(avgs)
    dt = [pd.Timestamp(k) for k in keys]
    add = {}
    for i in range(1, len(keys) - 1):
        nxt, prv = (dt[i + 1] - dt[i]).days, (dt[i] - dt[i - 1]).days
        if nxt == 1 and prv == 2:
            miss = (dt[i] - pd.Timedelta(days=1)).strftime("%Y-%m-%d")
            if miss not in avgs and miss not in add:
                v = (avgs[keys[i]] + avgs[keys[i - 1]]) / 2
                add[miss] = int(round(v, 1)) if fitbit else round(v, 1)
        if fitbit and nxt == 2 and prv == 1:
            miss = (dt[i] + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
            if miss not in avgs and miss not in add:
                add[miss] = int(round((avgs[keys[i]] + avgs[keys[i + 1]]) / 2, 1))
    out = dict(avgs); out.update(add)
    return dict(sorted(out.items()))


def two_night_alerts(dates):
    """Original rule: an alert on 'next' whenever two potential nights are consecutive."""
    alerts = []
    for a, b in zip(dates[:-1], dates[1:]):
        if (pd.Timestamp(b) - pd.Timestamp(a)).days == 1:
            alerts.append(b)
    return alerts


def nightsignal(nightly, fitbit=True, yellow=3, red=4):
    """nightly: DataFrame with columns date, avg_int. Returns dict with red and yellow alert dates."""
    avgs = {d: int(v) for d, v in zip(nightly["date"], nightly["avg_int"]) if pd.notna(v)}
    if len(avgs) < 2:
        return {"red": [], "yellow": [], "nights": len(avgs)}
    avgs = impute(avgs, fitbit)
    keys = list(avgs)
    vals = list(avgs.values())
    meds = {k: int(statistics.median(vals[: i + 1])) for i, k in enumerate(keys)}
    pot_red = [k for k in keys if avgs[k] >= meds[k] + red]
    pot_yel = [k for k in keys if avgs[k] >= meds[k] + yellow]
    reds = two_night_alerts(pot_red)
    yels = [d for d in two_night_alerts(pot_yel) if d not in set(reds)]
    return {"red": reds, "yellow": yels, "nights": len(keys)}
