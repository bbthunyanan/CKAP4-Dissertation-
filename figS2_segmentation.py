# Supplementary Figure S2. Cell segmentation and transcript assignment in a Xenium tile (160 x 160 µm).
#   (A) DAPI; composite of αSMA/vimentin (red), ATP1A1/CD45/E-cadherin (green), DAPI (blue)
#   (B) nuclei expanded by 0, 5 and 10 µm, boundaries on DAPI
#   (C) % transcripts assigned and median transcripts per cell vs expansion, Xenium software for comparison
#   (D) our 5 µm boundaries (pink), Xenium software boundaries (cyan), Cellpose centroids (yellow)
# Repeats module 11 (Otsu threshold + distance watershed on DAPI, then expand_labels). Needs data/segmentation_tile.
# Run from anywhere: python scripts/python/figS2_segmentation.py
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage as ndi
from skimage import feature, filters, measure, morphology, segmentation

os.chdir(Path(__file__).resolve().parents[2])   # workshop folder

D = "data/segmentation_tile"
PX = 0.2125                                     # µm per pixel
EXPANSIONS = [0, 2, 5, 10]
SHOWN = [0, 5, 10]
PINK, CYAN, YELLOW = (1, 0.2, 0.5), "cyan", "yellow"
OUT = "results/figS2_segmentation"
plt.rcParams.update({"svg.fonttype": "none", "font.size": 11})

img = {k: np.asarray(Image.open(f"{D}/{k}.png")).astype(float) / 255 for k in ["dapi", "boundary", "sma_vim"]}
tx = pd.read_csv(f"{D}/transcripts.csv.gz")
H, W = img["dapi"].shape
ext = [0, W * PX, H * PX, 0]

# ---- nuclei (module 11, section B) ----
dapi = filters.gaussian(img["dapi"], sigma=1)
fg = morphology.remove_small_objects(dapi > filters.threshold_otsu(dapi), min_size=int(8 / PX ** 2))
fg = ndi.binary_fill_holes(fg)
blobs = measure.label(fg)
dist = ndi.distance_transform_edt(fg)
peaks = feature.peak_local_max(dist, min_distance=int(2.5 / PX), labels=blobs, exclude_border=False)
markers = np.zeros_like(blobs); markers[tuple(peaks.T)] = np.arange(1, len(peaks) + 1)
nuclei = segmentation.watershed(-dist, markers, mask=fg)
cells = {d: segmentation.expand_labels(nuclei, distance=int(round(d / PX))) for d in EXPANSIONS}

# ---- transcript assignment (module 11, section D) ----
r = np.clip((tx.y_um / PX).astype(int), 0, H - 1); c = np.clip((tx.x_um / PX).astype(int), 0, W - 1)
rows = []
for d, lab in cells.items():
    cid = lab[r, c]
    rows.append(dict(expansion=d, pct=100 * (cid > 0).mean(), median=pd.Series(cid[cid > 0]).value_counts().median()))
S = pd.DataFrame(rows)
xen = tx.xenium_cell_id != "UNASSIGNED"
xen_pct, xen_med = 100 * xen.mean(), tx[xen].groupby("xenium_cell_id").size().median()
xc = pd.read_csv(f"{D}/xenium_cells.csv.gz")
ann = pd.read_csv(f"{D}/annotated_cells.csv.gz")
xb = pd.read_csv(f"{D}/xenium_cells_boundaries.csv.gz")
print(f"{len(tx):,} transcripts; nuclei {nuclei.max()} | Xenium cells {len(xc)} | Cellpose cells {len(ann)}")
print(S.round(1).to_string(index=False))
print(f"Xenium software: {xen_pct:.1f}% assigned, median {xen_med:.0f} transcripts per cell")

# ---- figure ----
fig = plt.figure(figsize=(20, 9.6))
gs = fig.add_gridspec(2, 5, height_ratios=[1, 1.45], hspace=0.22, wspace=0.06,
                      left=0.02, right=0.98, top=0.95, bottom=0.06)
dapi_rgb = np.dstack([img["dapi"]] * 3)


def image_axis(ax, title):
    ax.set_xticks([]); ax.set_yticks([]); ax.set_title(title, fontsize=11)
    ax.plot([ext[1] - 28, ext[1] - 8], [ext[2] - 8] * 2, color="white", lw=3, solid_capstyle="butt")
    ax.text(ext[1] - 18, ext[2] - 11, "20 µm", color="white", ha="center", va="bottom", fontsize=9)


axA1, axA2 = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])
axA1.imshow(img["dapi"], cmap="gray", extent=ext); image_axis(axA1, "DAPI")
axA2.imshow(np.clip(np.dstack([img["sma_vim"], img["boundary"], img["dapi"]]), 0, 1), extent=ext)
image_axis(axA2, "αSMA/vimentin · ATP1A1/CD45/E-cad · DAPI")
axA2.title.set_fontsize(9.5)

axB = []
for i, d in enumerate(SHOWN):
    ax = fig.add_subplot(gs[0, 2 + i]); axB.append(ax)
    ax.imshow(segmentation.mark_boundaries(dapi_rgb, cells[d], color=PINK), extent=ext)
    image_axis(ax, f"Nuclei expanded by {d} µm")

# C: two small plots stacked in the first two bottom columns
gsC = gs[1, 0:2].subgridspec(2, 1, hspace=0.55)
gsC = [gsC[0].subgridspec(1, 3, width_ratios=[0.22, 1, 0.1])[1], gsC[1].subgridspec(1, 3, width_ratios=[0.22, 1, 0.1])[1]]
axC1, axC2 = fig.add_subplot(gsC[0]), fig.add_subplot(gsC[1])
for ax, col, xv, lab, fmt in [(axC1, "pct", xen_pct, "Transcripts assigned (%)", "{:.1f}%"),
                              (axC2, "median", xen_med, "Median transcripts\nper cell", "{:.0f}")]:
    ax.plot(S.expansion, S[col], "o-", color="#c2185b", ms=7, lw=1.8, label="Nucleus expansion")
    for _, rr_ in S.iterrows():
        v = rr_[col] if col == "pct" else int(rr_[col] + 0.5)          # round halves up (248.5 -> 249)
        ax.text(rr_.expansion, rr_[col], "  " + fmt.format(v), va="top", ha="left", fontsize=9)
    ax.axhline(xv, color="#0097a7", ls="--", lw=1.4, label=f"Xenium software ({fmt.format(xv)})")
    ax.set_xticks(EXPANSIONS); ax.set_xlim(-0.8, 11.5)
    ax.set_ylabel(lab); ax.set_ylim(0, max(S[col].max(), xv) * 1.2)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="lower right", fontsize=8.5, frameon=False)
axC2.set_xlabel("Expansion distance (µm)")

# D
axD = fig.add_subplot(gs[1, 2:])
axD.imshow(segmentation.mark_boundaries(dapi_rgb, cells[5], color=PINK, mode="thick"), extent=ext)
axD.set_anchor("W")
for _, g in xb.groupby("cell_id"):
    axD.plot(g.x_um, g.y_um, color=CYAN, lw=0.8)
axD.scatter(ann.x_um, ann.y_um, s=14, c=YELLOW, edgecolors="k", linewidths=0.3, zorder=3)
axD.set_xlim(ext[0], ext[1]); axD.set_ylim(ext[2], ext[3])
image_axis(axD, "")
axD.legend(handles=[plt.Line2D([], [], color=PINK, lw=2, label=f"Watershed, 5 µm expansion ({nuclei.max()} cells)"),
                    plt.Line2D([], [], color=CYAN, lw=2, label=f"Xenium software ({len(xc)} cells)"),
                    plt.Line2D([], [], ls="", marker="o", color=YELLOW, mec="k", ms=7,
                               label=f"Cellpose centroids ({len(ann)} cells)")],
           loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False, fontsize=10)

fig.canvas.draw()
rr = fig.canvas.get_renderer(); inv = fig.transFigure.inverted()
bb = lambda ax: ax.get_tightbbox(rr).transformed(inv)
top1 = max(bb(a).y1 for a in [axA1, axA2] + axB); top2 = max(bb(a).y1 for a in (axC1, axD))
for s_, ax, yt in [("A", axA1, top1), ("B", axB[0], top1), ("C", axC1, top2), ("D", axD, top2)]:
    fig.text(bb(ax).x0 - (0.005 if s_ != "C" else 0.01), yt + 0.005, s_, fontsize=20, fontweight="bold",
             ha="left", va="bottom")

fig.savefig(f"{OUT}.svg", bbox_inches="tight", dpi=300)
fig.savefig(f"{OUT}.png", dpi=300, bbox_inches="tight")
print("Saved", f"{OUT}.svg", "and", f"{OUT}.png")
