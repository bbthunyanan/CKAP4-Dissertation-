# Figure 5. Tissue architecture and CKAP4 distribution in the Xenium section.
#   (A) cells colored by broad cell type  (B) cells colored by region  (C) CKAP4 transcripts per cell, capped at 6
# Needs results/xenium_crop_normalised.h5ad (module 12). Axes in µm, y pointing down as in the image.
# Run from anywhere: python scripts/python/fig5_xenium.py
import os
from pathlib import Path

import anndata as ad
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

os.chdir(Path(__file__).resolve().parents[2])   # workshop folder

CAP = 6
PT = 1.3                                        # marker area per cell (pt^2); ~ cell spacing at this size
OUT = "results/fig5_xenium"
# Broad types in legend order, grouped by lineage; one distinct color each.
TYPE_COLOURS = {
    # hepatocyte / tumor clusters
    "Hep_1": "#e15759", "Hep_2": "#f28e2b", "Hep_4": "#ff9d9a", "Hep_5": "#edc948",
    "Hep_6": "#d4a6c8", "Hep_7": "#b07aa1", "Hep_cycl": "#9c755f", "Cholangio": "#7f3c8d",
    # stromal
    "Fibroblasts": "#59a14f", "Pericytes": "#a6d96a", "Endothelial": "#1b7837",
    # immune
    "Lymphoid": "#4e79a7", "B": "#a0cbe8", "Plasma": "#17becf", "Myeloid": "#76b7b2",
    # other
    "Noise": "#cfcfcf",
}
REGION_COLOURS = {"tumour": ("Tumor", "#e57373"), "non_tumour": ("Non-tumor", "#64b5f6"),
                  "outside": ("Unassigned", "#cfcfcf")}

plt.rcParams.update({"svg.fonttype": "none", "font.size": 11})
o = ad.read_h5ad("results/xenium_crop_normalised.h5ad", backed="r").obs
x, y = o.x_um.values, o.y_um.values
assert set(o.cell_type_broad.unique()) <= set(TYPE_COLOURS), set(o.cell_type_broad.unique()) - set(TYPE_COLOURS)

fig = plt.figure(figsize=(18, 8.2))
W, GAP, L, B0, H = 0.29, 0.035, 0.045, 0.33, 0.6
axA, axB, axC = [fig.add_axes([L + i * (W + GAP), B0, W, H]) for i in range(3)]

# A: broad cell types (draw rare types last so they stay visible)
n = o.cell_type_broad.value_counts()
for t in n.index:
    m = (o.cell_type_broad == t).values
    axA.scatter(x[m], y[m], s=PT, color=TYPE_COLOURS[t], linewidths=0, rasterized=True)
handles = [Line2D([], [], ls="", marker="o", ms=7, color=c, label=f"{t} ({n.get(t, 0):,})")
           for t, c in TYPE_COLOURS.items() if t in n]
axA.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=3, fontsize=9,
           frameon=False, columnspacing=0.8, handletextpad=0.1)

# B: region
reg_n = o.tumour_region.value_counts()
axB.scatter(x, y, s=PT, c=o.tumour_region.map({k: v[1] for k, v in REGION_COLOURS.items()}).values,
            linewidths=0, rasterized=True)
axB.legend(handles=[Line2D([], [], ls="", marker="o", ms=7, color=c, label=f"{lab} ({reg_n.get(k, 0):,})")
                    for k, (lab, c) in REGION_COLOURS.items()],
           loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=1, fontsize=9.5, frameon=False, handletextpad=0.1)

# C: CKAP4 transcripts per cell, high values drawn on top
ck = o.CKAP4_counts.values
order = np.argsort(ck, kind="stable")
sc_ = axC.scatter(x[order], y[order], s=PT, c=np.minimum(ck[order], CAP), cmap="magma_r", vmin=0, vmax=CAP,
                  linewidths=0, rasterized=True)
cax = fig.add_axes([L + 2 * (W + GAP) + W * 0.15, B0 - 0.12, W * 0.7, 0.018])
cb = fig.colorbar(sc_, cax=cax, orientation="horizontal", ticks=range(CAP + 1))
cb.ax.set_xticklabels([str(i) for i in range(CAP)] + [f"≥{CAP}"])
cb.set_label("CKAP4 transcripts per cell", fontsize=10)

for ax, s in [(axA, "A"), (axB, "B"), (axC, "C")]:
    ax.set_xlim(-50, 4550); ax.set_ylim(4550, -50)          # y down, as in the image
    ax.set_aspect("equal")
    ax.set_xticks(range(0, 4501, 1000)); ax.set_yticks(range(0, 4501, 1000))
    ax.set_xlabel("x (µm)"); ax.set_ylabel("y (µm)" if s == "A" else "")
    ax.tick_params(labelsize=9.5)
    ax.text(-0.02 if s != "A" else -0.13, 1.02, s, transform=ax.transAxes, fontsize=20, fontweight="bold",
            ha="left", va="bottom")

fig.savefig(f"{OUT}.svg", bbox_inches="tight", dpi=300)
fig.savefig(f"{OUT}.png", dpi=300, bbox_inches="tight")
print("Saved", f"{OUT}.svg", "and", f"{OUT}.png")
