"""
Online CuSum detector of Mishra et al. (2020), ported from the authors' R code
(github.com/mwgrassgreen/WearableDetection, R/detection_fn.R). Defaults follow the original.

Resting heart rate: per-minute median HR; minutes with steps and the 10 minutes after
them are removed; the first 28 days (10-min trailing mean) form the baseline.
Hourly z = (hourly mean - mu_h) / sigma_h, clipped to [-4, 4], where mu_h and sigma_h
are taken over all baseline minutes of clock hour h.
CuSum: w_t = max(0, w_{t-1} + z_t - r), r = 0.5 * q90(baseline z).
Risk: empirical null from the baseline CuSum path (max over k steps after each run start).
Alarm: first hour with risk > 0.99 in a run longer than 48 h whose maximum occurs after
24 h. Days without an alarm join a sliding 28-day baseline.
Addition not in the original: causal_alarm_time, the first hour at which the alarm
conditions are met using past data only.
"""
import numpy as np
import pandas as pd

SMOOTH_K = 10
REST_MIN = 10
BASE_NUM = 28
RES_QUAN = 0.9
Z_CLIP = 4.0
PVAL_THRES = 0.01
MAX_HOUR = 24
DUR_HOUR = 48


def day_matrices(hr_min, steps_min):
    """Return (days, HR matrix days x 1440, rest-exclusion mask days x 1440)."""
    hr_min = hr_min.sort_index()
    days = pd.DatetimeIndex(sorted(hr_min.index.normalize().unique()))
    # R code: if there is a gap of >= 60 days, keep only data after the last gap
    gaps = np.diff(days.values).astype("timedelta64[D]").astype(int)
    if (gaps >= 60).any():
        days = days[np.where(gaps >= 60)[0][-1] + 1:]
    H = np.full((len(days), 1440), np.nan)
    pos = {d: i for i, d in enumerate(days)}
    di = hr_min.index.normalize()
    mi = hr_min.index.hour * 60 + hr_min.index.minute
    for d, m, v in zip(di, mi, hr_min.values):
        if d in pos:
            H[pos[d], m] = v
    E = np.zeros_like(H, dtype=bool)
    st = steps_min[steps_min > 0]
    for d, m in zip(st.index.normalize(), st.index.hour * 60 + st.index.minute):
        if d in pos:
            E[pos[d], m:min(1440, m + REST_MIN + 1)] = True
    return days, H, E


def smooth_concat(X):
    """Trailing 10-min mean over the days concatenated in time order (R: c(X), rollmean)."""
    x = X.ravel()                              # rows = days, so this is day1 then day2 ...
    s = pd.Series(x).rolling(SMOOTH_K, min_periods=SMOOTH_K).mean().values
    s[np.isnan(x)] = np.nan
    return s.reshape(X.shape)


def base_stats(B):
    """B: baseline days x 1440 (rest-filtered). Returns centre, spread, z (days x 24), r."""
    bins = B.reshape(B.shape[0], 24, 60)                 # day, hour, minute
    allmin = bins.transpose(1, 0, 2).reshape(24, -1)     # hour x all minutes
    with np.errstate(all="ignore"):
        cen = np.nanmean(allmin, axis=1)
        sd = np.nanstd(allmin, axis=1, ddof=1)
        z = (np.nanmean(bins, axis=2) - cen) / sd
    z = np.clip(z, -Z_CLIP, Z_CLIP)
    r = np.nanquantile(z, RES_QUAN) / 2.0
    return cen, sd, z, r


def cusum_path(zs, r, w0=0.0):
    out, w = [], w0
    for z in zs:
        w = max(0.0, w + z - r)
        out.append(w)
    return np.array(out)


def run_index(w, prev_ind=0):
    ind = np.zeros(len(w), dtype=int)
    for i, v in enumerate(w):
        if v > 0:
            ind[i] = (prev_ind if i == 0 else ind[i - 1]) + 1
    return ind


def null_ecdf(bt):
    """List of sorted arrays; element k-1 is the null for run index k."""
    n = len(bt)
    ind0 = [i for i in range(n - 1) if bt[i] == 0 and bt[i + 1] > 0]
    if not ind0:
        return []
    max_step = 1 if len(ind0) == 1 else int(np.max(np.diff(ind0)))
    table = []
    for k in range(1, max_step + 1):
        vals = [bt[s:s + k + 1].max() for s in ind0 if s + k < n]
        table.append(np.sort(vals))
    return table


def risk_of(table, j, w):
    if j > len(table):
        return 1.0
    if j >= 2:
        v = table[j - 1]
        return np.searchsorted(v, w - 0.001, side="right") / len(v) if len(v) else np.nan
    return np.nan


def run_detector(hr_min, steps_min):
    """Returns an hourly DataFrame (z, w, run, risk) and the list of alarms."""
    days, H, E = day_matrices(hr_min, steps_min)
    if len(days) <= BASE_NUM:
        return None, []
    B = smooth_concat(H[:BASE_NUM])
    B[E[:BASE_NUM]] = np.nan
    cen, sd, zb, r = base_stats(B)
    times, zs = [], []
    for i in range(BASE_NUM):
        for h in range(24):
            if not np.isnan(zb[i, h]):
                times.append(days[i] + pd.Timedelta(hours=h)); zs.append(zb[i, h])
    bt = cusum_path(zs, r)
    table = null_ecdf(bt)
    bind = run_index(bt)
    rows = [(t, z, w, j, risk_of(table, j, w)) for t, z, w, j in zip(times, zs, bt, bind)]
    base = list(B)
    w_last, j_last = (bt[-1] if len(bt) else 0.0), (bind[-1] if len(bind) else 0)
    for i in range(BASE_NUM, len(days)):
        x = H[i].copy()
        x[E[i]] = np.nan                       # raw HR for test days, as in the R code
        with np.errstate(all="ignore"):
            z = np.clip((np.nanmean(x.reshape(24, 60), axis=1) - cen) / sd, -Z_CLIP, Z_CLIP)
        keep = ~np.isnan(z)
        if keep.sum() < 2:
            continue
        zd = z[keep]
        wd = cusum_path(zd, r, w0=w_last)
        jd = run_index(wd, prev_ind=j_last)
        rd = [risk_of(table, j, w) for j, w in zip(jd, wd)]
        hrs = np.where(keep)[0]
        rows += [(days[i] + pd.Timedelta(hours=int(h)), zz, ww, jj, rr)
                 for h, zz, ww, jj, rr in zip(hrs, zd, wd, jd, rd)]
        w_last, j_last = wd[-1], jd[-1]
        if not np.any(np.nan_to_num(rd, nan=0.0) > 1 - PVAL_THRES):
            base.append(x)
            base = base[-BASE_NUM:]
            cen, sd, zb2, r = base_stats(np.array(base))
            zz = zb2[~np.isnan(zb2)]
            bt2 = cusum_path(zz, r)
            table = null_ecdf(bt2)
    h = pd.DataFrame(rows, columns=["hour", "z", "w", "run", "risk"]).set_index("hour")
    h.index = pd.DatetimeIndex(h.index)
    return h, find_alarms(h)


def find_alarms(h):
    alarms = []
    risk = h["risk"].fillna(0.0).values
    w = h["w"].values
    pos = h["run"].values > 0
    i, n = 0, len(h)
    while i < n:
        if not pos[i]:
            i += 1; continue
        j = i
        while j + 1 < n and pos[j + 1]:
            j += 1
        seg = slice(i, j + 1)
        hit = np.where(risk[seg] > 1 - PVAL_THRES)[0]
        run_len = j - i + 1
        peak_num = int(np.argmax(w[seg])) + 1           # 1-based like R which.max
        if len(hit) and run_len > DUR_HOUR and peak_num > MAX_HOUR:
            # causal confirmation: first k where a hit is already seen, k > 48, running-peak index > 24
            seen = np.cumsum(risk[seg] > 1 - PVAL_THRES) > 0
            run_peak = np.array([int(np.argmax(w[i:i + k + 1])) + 1 for k in range(run_len)])
            ok = seen & (np.arange(1, run_len + 1) > DUR_HOUR) & (run_peak > MAX_HOUR)
            alarms.append({
                "run_start": h.index[i], "alarm_time": h.index[i + hit[0]],
                "causal_alarm_time": h.index[i + int(np.argmax(ok))] if ok.any() else pd.NaT,
                "run_hours": run_len, "peak_hour": peak_num, "max_w": float(w[seg].max())})
        i = j + 1
    return alarms
