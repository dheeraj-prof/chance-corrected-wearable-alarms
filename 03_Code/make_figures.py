"""
Build Figs. 2-5 of the paper (PDF and PNG) from the saved result files.
"""
import glob
import json
import os

import paths  # noqa: F401  (creates the output folders)
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
B = os.path.join(HERE, "..", "04_Results", "baselines")
P = os.path.join(HERE, "..", "02_Data", "processed")
F = os.path.join(HERE, "..", "04_Results", "figures")
os.makedirs(F, exist_ok=True)
BLUE, ORANGE, GREY, INK, INK2 = "#257de0", "#f47230", "#8c8c8c", "#191919", "#666666"
plt.rcParams.update({"font.size": 8, "font.family": "sans-serif", "axes.edgecolor": INK2,
                     "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6})


def num(s):
    """'0.75 [0.65, 0.84]' -> (0.75, 0.65, 0.84)"""
    v = [float(x) for x in re.findall(r"-?\d+\.\d+|-?\d+", str(s))]
    return tuple(v[:3]) if len(v) >= 3 else (np.nan,) * 3


def save(fig, name):
    fig.savefig(os.path.join(F, name + ".pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(F, name + ".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


# ---------- Fig. 2 (paper): reproduction of the published CuSum alarm rates ----------
s = pd.read_csv(os.path.join(B, "cusum_phase1_summary.csv")).dropna(subset=["alarms_per_30d", "published_alarms_per_30d"])
r = np.corrcoef(s["alarms_per_30d"], s["published_alarms_per_30d"])[0, 1]
fig, ax = plt.subplots(figsize=(3.4, 3.0))
jit = np.random.default_rng(1).normal(0, 0.012, len(s))
ax.scatter(s["published_alarms_per_30d"] + jit, s["alarms_per_30d"], s=14, color=BLUE,
           edgecolor="white", linewidth=0.6, zorder=3)
lim = [0, max(s["alarms_per_30d"].max(), s["published_alarms_per_30d"].max()) * 1.08]
ax.plot(lim, lim, color=GREY, linestyle="--", linewidth=1, zorder=2)
ax.text(lim[1] * 0.70, lim[1] * 0.62, "identity line", color=INK2, ha="left", rotation=40)
ax.set_xlim(lim); ax.set_ylim(lim)
ax.set_xlabel("Published CuSum alarms per 30 days")
ax.set_ylabel("Re-implemented CuSum alarms per 30 days")
ax.set_title(f"Phase 1, {len(s)} recordings, Pearson r = {r:.2f}", color=INK, fontsize=8)
save(fig, "fig1_cusum_reproduction")

# ---------- Fig. 4 (paper): alarm-budget curves versus chance (Phase 2) ----------
c = pd.read_csv(os.path.join(B, "nightsignal_curve.csv"))
cus = pd.read_csv(os.path.join(B, "cusum_paired_chance.csv"))
cush = pd.read_csv(os.path.join(B, "cusum_headline_both.csv"))
fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.9), sharey=True)
for ax, sub, col, mk, cus_set, cus_head in [
        (axes[0], "Fitbit", BLUE, "o", "Phase 2 Fitbit", "CuSum causal | Phase 2 Fitbit"),
        (axes[1], "Apple/other", ORANGE, "s", "Phase 2 Apple/other", "CuSum causal | Phase 2 Apple/other")]:
    d = c[(c["phase"] == 2) & (c["subset"] == sub)].sort_values("threshold")
    fa = np.array([num(x)[0] for x in d["healthy_false_alarms_per_30d"]])
    se = np.array([num(x)[0] for x in d["sens_paired"]])
    ch = np.array([num(x)[0] for x in d["chance_paired"]])
    ax.plot(fa, se, color=col, marker=mk, markersize=5, linewidth=2, label="NightSignal", zorder=3)
    ax.plot(fa, ch, color=GREY, marker=mk, markersize=4, markerfacecolor="white", linestyle="--",
            linewidth=1.5, label="Chance (same alarms, fake dates)", zorder=2)
    for x, y, t in zip(fa, se, d["threshold"]):
        ax.annotate(f"+{t}", (x, y), textcoords="offset points", xytext=(4, 4), fontsize=7, color=INK2)
    cp = cus[cus["set"] == cus_set].iloc[0]
    cx = num(cush[cush["method"] == cus_head].iloc[0]["healthy_false_alarms_per_30d"])[0]
    ax.scatter([cx], [num(cp["sens_paired"])[0]], marker="D", s=30, color=INK, zorder=4)
    ax.scatter([cx], [num(cp["chance_paired"])[0]], marker="D", s=30, facecolor="white", edgecolor=INK, zorder=4)
    ax.annotate("CuSum", (cx, num(cp["sens_paired"])[0]), textcoords="offset points", xytext=(5, -10), fontsize=7)
    n = int(d["n_paired"].iloc[0])
    ax.set_title(f"{sub} ({n} infections)", color=INK, fontsize=8)
    ax.set_xlabel("False alarms per 30 days (no reported infection)")
    ax.set_ylim(0, 1)
axes[0].set_ylabel("Share of infections with an alarm\n(window: 14 days before to 7 after onset)")
from matplotlib.lines import Line2D
handles, labels = axes[0].get_legend_handles_labels()
handles += [Line2D([], [], marker="D", color=INK, linestyle="", markersize=5),
            Line2D([], [], marker="D", markerfacecolor="white", markeredgecolor=INK, linestyle="", markersize=5)]
labels += ["CuSum (original settings)", "CuSum chance"]
axes[0].legend(handles, labels, loc="lower right", frameon=False, fontsize=6.5)
save(fig, "fig2_budget_curves_vs_chance")

# ---------- Fig. 3 (paper): excess detection over chance at the original settings ----------
items = []
for _, rr in cus.iterrows():
    if rr["set"].startswith("Phase 2"):
        items.append((f"CuSum | {rr['set'].replace('Phase 2 ', '').replace('all', 'all devices')}", num(rr["difference"]), int(rr["n_paired"])))
for sub, lab in [("all", "all devices"), ("Fitbit", "Fitbit"), ("Apple/other", "Apple/other")]:
    rr = c[(c["phase"] == 2) & (c["subset"] == sub) & (c["threshold"] == 4)].iloc[0]
    items.append((f"NightSignal | {lab}", num(rr["difference"]), int(rr["n_paired"])))
fig, ax = plt.subplots(figsize=(3.6, 2.6))
for i, (lab, (m, lo, hi), n) in enumerate(items[::-1]):
    col = ORANGE if "Apple" in lab else BLUE if "Fitbit" in lab else INK
    mk = "s" if "Apple" in lab else "o" if "Fitbit" in lab else "D"
    ax.plot([lo, hi], [i, i], color=col, linewidth=2, solid_capstyle="round")
    ax.plot([m], [i], marker=mk, color=col, markersize=6, markeredgecolor="white", markeredgewidth=0.8)
    ax.text(0.62, i, f"{m:+.2f}  (n={n})", va="center", fontsize=7, color=INK)
ax.axvline(0, color=GREY, linestyle="--", linewidth=1)
ax.set_yticks(range(len(items))); ax.set_yticklabels([x[0] for x in items[::-1]])
ax.set_xlim(-0.5, 0.85)
ax.set_xlabel("Detection minus chance (paired, 95% CI)")
ax.set_title("Phase 2, original thresholds", color=INK, fontsize=8)
save(fig, "fig3_excess_over_chance")

# ---------- Fig. 5 (paper): night-level mechanism by device ----------
pos = pd.read_csv(os.path.join(P, "labels_phase2.csv"), parse_dates=["event_date"])
devmap = {}
for f in glob.glob(os.path.join(B, "phase2", "cusum_*.json")):
    d = json.load(open(f)); devmap[d["user"]] = "Fitbit" if d["device"] == "Fitbit" else ("Apple/other" if d["device"] else None)
for _, rr in pos.iterrows():
    devmap[rr["user"]] = "Fitbit" if rr["device_reported"] == "Fitbit" else "Apple/other"
ev = dict(zip(pos["user"], pos["event_date"]))
prof, samples = [], []
for f in glob.glob(os.path.join(P, "nightly_phase2", "*.csv")):
    uid = os.path.basename(f)[:-4]
    nd = pd.read_csv(f).dropna(subset=["date"])
    if len(nd) < 28 or devmap.get(uid) is None:
        continue
    nd = nd.sort_values("date"); v = nd["avg_int"].astype(float).values
    med = np.array([np.median(v[:i]) if i >= 7 else np.nan for i in range(len(v))])
    if uid in ev:
        rel = (pd.to_datetime(nd["date"]) - ev[uid]).dt.days.values
        for x, dv in zip(rel, v - med):
            if -21 <= x <= 14 and not np.isnan(dv):
                prof.append((devmap[uid], x, dv, uid))
    else:
        samples.append((devmap[uid], float(nd["n"].median())))
prof = pd.DataFrame(prof, columns=["device", "rel", "dev", "user"])
samples = pd.DataFrame(samples, columns=["device", "n"])
prof["bin"] = (np.floor((prof["rel"] + 1) / 3) * 3).astype(int)    # 3-day bins centred on -21..15
fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8), gridspec_kw={"width_ratios": [2.2, 1], "wspace": 0.45})
ax = axes[0]
for dv, col, mk in [("Fitbit", BLUE, "o"), ("Apple/other", ORANGE, "s")]:
    g = prof[prof["device"] == dv].groupby("bin")["dev"]
    m, se, k = g.mean(), g.std() / np.sqrt(g.count()), g.count()
    ax.fill_between(m.index, m - 1.96 * se, m + 1.96 * se, color=col, alpha=0.15, linewidth=0)
    ax.plot(m.index, m.values, color=col, marker=mk, markersize=3, linewidth=2,
            label=f"{dv} ({prof[prof['device']==dv]['user'].nunique()} infected)")
ax.axvline(0, color=GREY, linestyle="--", linewidth=1); ax.axhline(0, color=GREY, linewidth=0.8)
ax.text(0.4, ax.get_ylim()[0] + 0.3, "onset / test", fontsize=7, color=INK2)
ax.set_xlabel("Days relative to symptom onset or test date (3-day bins)")
ax.set_ylabel("Overnight resting HR minus\nrunning median (bpm)")
ax.legend(frameon=False, fontsize=7, loc="upper left")
ax = axes[1]
data = [samples[samples["device"] == d]["n"].values for d in ["Fitbit", "Apple/other"]]
bp = ax.boxplot(data, tick_labels=["Fitbit", "Apple/other"], showfliers=False, widths=0.5, patch_artist=True,
                medianprops={"color": INK, "linewidth": 1.5})
for patch, col in zip(bp["boxes"], [BLUE, ORANGE]):
    patch.set_facecolor(col); patch.set_alpha(0.35); patch.set_edgecolor(col)
for i, d in enumerate(data):
    ax.text(i + 1.3, np.median(d), f"median {np.median(d):.0f}", va="center", fontsize=7, color=INK)
ax.set_ylabel("Resting HR samples per night")
ax.set_xlim(0.5, 2.9)
ax.set_title(f"{len(data[0])} vs {len(data[1])} people", color=INK, fontsize=8)
save(fig, "fig4_device_mechanism")
print("figures written to", os.path.abspath(F))
