"""
Personal heart-rate model (ridge regression) with a per-person calibrated alarm threshold.

Features: three circadian harmonic pairs, log steps at t, t-1, t-2, weekend flag, sleep
minutes. Trained on the last 28 accepted days. Daily score = mean residual / (1.4826 MAD).
EWMA (lambda = 0.4) of daily scores; threshold = conformal (1 - alpha) quantile of
out-of-fold baseline scores; 7-day refractory period; alarm at the end of the day.
"""
import numpy as np
import pandas as pd

BASE_NUM = 28          # baseline days (same as CuSum)
MIN_HOURS = 12         # a day needs >= 12 valid hours to be scored
MIN_HR_MIN = 30        # a valid hour has >= 30 minutes of HR
LAM_EWMA = 0.4
RIDGE = 1.0
REFRACTORY_D = 7
N_FOLDS = 4


def features(h):
    """Design matrix from an hourly frame (index = hour timestamps)."""
    hod = h.index.hour.values
    cols = [np.ones(len(h))]
    for k in (1, 2, 3):
        cols += [np.sin(2 * np.pi * k * hod / 24), np.cos(2 * np.pi * k * hod / 24)]
    st = np.log1p(h["steps"].fillna(0).values)
    cols += [st, np.r_[0, st[:-1]], np.r_[0, 0, st[:-2]]]
    cols.append((h.index.dayofweek.values >= 5).astype(float))
    if h["sleep_min"].notna().any():
        cols.append(h["sleep_min"].fillna(0).values / 60.0)
    return np.column_stack(cols)


def ridge_fit(X, y):
    mu, sd = X[:, 1:].mean(0), X[:, 1:].std(0) + 1e-9
    Z = np.column_stack([X[:, 0], (X[:, 1:] - mu) / sd])
    A = Z.T @ Z + RIDGE * np.eye(Z.shape[1]); A[0, 0] -= RIDGE   # no penalty on intercept
    beta = np.linalg.solve(A, Z.T @ y)
    return beta, mu, sd


def ridge_pred(model, X):
    beta, mu, sd = model
    return np.column_stack([X[:, 0], (X[:, 1:] - mu) / sd]) @ beta


def conformal_quantile(v, alpha):
    v = np.sort(np.asarray(v)[~np.isnan(v)])
    n = len(v)
    k = int(np.ceil((n + 1) * (1 - alpha)))
    return np.inf if k > n else v[k - 1]


def ewma_path(s, lam=LAM_EWMA, m0=0.0):
    out, m = [], m0
    for x in s:
        m = lam * x + (1 - lam) * m
        out.append(m)
    return np.array(out)


def run_pdt(hourly, alpha=0.02, use_sleep=True, use_steps=True, night_only=False):
    """hourly: frame from step1b. Returns daily frame and list of alarms."""
    h = hourly.copy()
    if not use_sleep:
        h["sleep_min"] = np.nan
    X_all = features(h)
    if not use_steps:
        X_all[:, 7:10] = 0.0
    y_all = h["hr_mean"].values
    valid = (h["hr_n"].values >= MIN_HR_MIN) & ~np.isnan(y_all)
    if night_only:
        valid &= (h.index.hour.values < 6)
    day = h.index.normalize()
    days = pd.DatetimeIndex(sorted(day.unique()))
    min_h = 4 if night_only else MIN_HOURS
    good = [d for d in days if valid[day == d].sum() >= min_h]
    if len(good) <= BASE_NUM + 1:
        return None, []
    idx = {d: np.where((day == d) & valid)[0] for d in good}

    def calibrate(base_days):
        rows = np.concatenate([idx[d] for d in base_days])
        model = ridge_fit(X_all[rows], y_all[rows])
        # out-of-fold residuals by day folds -> sigma and calibration scores
        folds = np.array_split(np.arange(len(base_days)), N_FOLDS)
        oof = {}
        for f in folds:
            test_d = [base_days[i] for i in f]
            train_rows = np.concatenate([idx[d] for j, d in enumerate(base_days) if j not in set(f)])
            m = ridge_fit(X_all[train_rows], y_all[train_rows])
            for d in test_d:
                oof[d] = y_all[idx[d]] - ridge_pred(m, X_all[idx[d]])
        res = np.concatenate(list(oof.values()))
        sigma = 1.4826 * np.median(np.abs(res - np.median(res))) + 1e-6
        s_base = np.array([np.mean(oof[d] / sigma) for d in base_days])
        thr = conformal_quantile(ewma_path(s_base), alpha)
        return model, sigma, thr

    base = list(good[:BASE_NUM])
    model, sigma, thr = calibrate(base)
    m_prev, last_alarm, out, alarms = 0.0, None, [], []
    for d in good[BASE_NUM:]:
        r = y_all[idx[d]] - ridge_pred(model, X_all[idx[d]])
        s = float(np.mean(r / sigma))
        m_prev = LAM_EWMA * s + (1 - LAM_EWMA) * m_prev
        alarm_now = m_prev > thr and (last_alarm is None or (d - last_alarm).days >= REFRACTORY_D)
        if alarm_now:
            last_alarm = d
            alarms.append({"alarm_time": d + pd.Timedelta(days=1), "day": d,
                           "score": s, "ewma": m_prev, "threshold": thr})
        out.append((d, s, m_prev, thr, alarm_now))
        if m_prev <= thr:                       # accepted day -> joins the baseline
            base = (base + [d])[-BASE_NUM:]
            model, sigma, thr = calibrate(base)
    daily = pd.DataFrame(out, columns=["day", "score", "ewma", "threshold", "alarm"]).set_index("day")
    return daily, alarms
