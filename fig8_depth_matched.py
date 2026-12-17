# Figure 8. CKAP4 in myCAFs after controlling for transcript depth (Xenium fibroblasts only, n = 12,224).
#   (A) % CKAP4-positive cells and median depth in myCAFs, iCAFs and other fibroblasts
#   (B) % CKAP4-positive in the lowest and highest myCAF quarter within six depth strata (log x axis)
# Reads results/15_class_summary.csv and results/15_depth_strata.csv, written by
# scripts/python/15_capstone_ckap4_mycaf.py (the fibroblasts-only version).
# Run from anywhere: python scripts/python/fig8_depth_matched.py
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import FixedLocator, NullLocator

os.chdir(Path(__file__).resolve().parents[2])   # workshop folder

OUT = "results/fig8_depth_matched"
CLASS_COLOURS = {"myCAF": "#c2185b", "iCAF": "#5c8fbf", "other": "0.65"}
LOW, HIGH = "0.5", "#c2185b"
plt.rcParams.update({"svg.fonttype": "none", "font.size": 11})

cls = pd.read_csv("results/15_class_summary.csv", index_col=0).loc[list(CLASS_COLOURS)]
S = pd.read_csv("results/15_depth_strata.csv")
assert cls.n.sum() == 12224, "expected the fibroblasts-only run of module 15 (12,224 cells)"

fig, (axA, axB) = plt.subplots(1, 2, figsize=(13, 5.2), gridspec_kw=dict(width_ratios=[1, 1.7], wspace=0.28))

# A: % CKAP4-positive per class; n and median depth under each bar
x = range(len(cls))
axA.bar(x, cls.pct_CKAP4_pos, color=[CLASS_COLOURS[c] for c in cls.index], width=0.62)
for xi, (c, r) in zip(x, cls.iterrows()):
    axA.text(xi, r.pct_CKAP4_pos + 0.8, f"{r.pct_CKAP4_pos:.1f}%", ha="center", va="bottom", fontsize=10.5)
axA.set_xticks(list(x))
half_up = lambda v: int(v + 0.5)   # 804.5 -> 805, as in the text (Python's own rounding would give 804)
axA.set_xticklabels([f"{'Other' if c == 'other' else c}\nn = {int(r.n):,}\ndepth {half_up(r.depth):,}"
                     for c, r in cls.iterrows()], fontsize=10)
axA.set_ylim(0, 45); axA.set_ylabel("CKAP4-positive cells (%)")
axA.set_title("Fibroblast classes", fontsize=11)
axA.spines[["top", "right"]].set_visible(False)

# B: lowest vs highest myCAF quarter per depth stratum
axB.plot(S.median_depth, S.pct_pos_low_myCAF, "o-", color=LOW, lw=1.8, ms=7, label="Lowest myCAF quarter")
axB.plot(S.median_depth, S.pct_pos_high_myCAF, "o-", color=HIGH, lw=1.8, ms=7, label="Highest myCAF quarter")
for _, r in S.iterrows():
    axB.plot([r.median_depth] * 2, [r.pct_pos_low_myCAF, r.pct_pos_high_myCAF], color="0.8", lw=1, zorder=0)
    if r.difference < 4:      # gap too small to label between the points: put it above the upper point
        axB.text(r.median_depth, r.pct_pos_high_myCAF + 2.2, f"+{r.difference:.1f}", ha="center", va="bottom",
                 fontsize=9, color="0.35")
    else:
        axB.text(r.median_depth * 1.035, (r.pct_pos_low_myCAF + r.pct_pos_high_myCAF) / 2, f"+{r.difference:.1f}",
                 ha="left", va="center", fontsize=9, color="0.35")
axB.set_xscale("log")
ticks = [250, 500, 1000, 1500]
axB.xaxis.set_major_locator(FixedLocator(ticks)); axB.xaxis.set_minor_locator(NullLocator())
axB.set_xticklabels([f"{t:,}" for t in ticks])
axB.set_xlim(200, 2000); axB.set_ylim(0, 70)
axB.set_xlabel("Median transcripts per cell in depth stratum (log scale)")
axB.set_ylabel("CKAP4-positive cells (%)")
axB.set_title("Within six depth strata (difference in points)", fontsize=11)
axB.legend(loc="upper left", frameon=False, fontsize=10)
axB.spines[["top", "right"]].set_visible(False)

fig.canvas.draw()
rr = fig.canvas.get_renderer(); inv = fig.transFigure.inverted()
top = max(ax.get_tightbbox(rr).transformed(inv).y1 for ax in (axA, axB))
for s, ax in [("A", axA), ("B", axB)]:
    fig.text(ax.get_tightbbox(rr).transformed(inv).x0 - 0.01, top + 0.01, s, fontsize=20, fontweight="bold",
             ha="left", va="bottom")

fig.savefig(f"{OUT}.svg", bbox_inches="tight")
fig.savefig(f"{OUT}.png", dpi=300, bbox_inches="tight")
print("Saved", f"{OUT}.svg", "and", f"{OUT}.png")
