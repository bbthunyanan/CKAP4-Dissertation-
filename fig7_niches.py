# Figure 7. Cellular neighborhoods and niches.
#   (A) neighborhood enrichment z-scores between eight cell classes (module 14, 10-NN graph, 100 permutations)
#   (B) tissue map colored by niche (k-means, k = 6, on 20-NN composition; same seed as module 14)
#   (C) % CKAP4-positive fibroblasts per niche, with fibroblast number and median depth
# Needs results/xenium_crop_normalised.h5ad (module 12) and results/14_enrichment.csv (module 14).
# Run from anywhere: python scripts/python/fig7_niches.py
import os
from pathlib import Path

import anndata as ad
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from sklearn.cluster import KMeans
from sklearn.neighbors import NearestNeighbors

os.chdir(Path(__file__).resolve().parents[2])   # workshop folder

CLIP = 50
PT = 1.3
OUT = "results/fig7_niches"
# heatmap order and display names (module 14 uses British "tumour" in its labels)
CLASSES = [("hepatocyte/tumour", "Hepatocyte/tumor"), ("cholangiocyte", "Cholangiocyte"),
           ("fibroblast", "Fibroblast"), ("pericyte", "Pericyte"), ("endothelial", "Endothelial"),
           ("myeloid", "Myeloid"), ("T/NK", "T/NK"), ("B/plasma", "B/plasma")]
# k-means label -> (name, color), identified from the niche make-up; the cell counts are checked below
NICHES = {4: ("Tumor core", "#b2182b", 33264), 0: ("Tumor with stroma", "#f4a582", 28562),
          5: ("Tumor border", "#b07aa1", 12951), 3: ("Capsule stroma", "#59a14f", 11637),
          1: ("Vascular", "#edc948", 8565), 2: ("Immune aggregate", "#4e79a7", 12752)}

plt.rcParams.update({"svg.fonttype": "none", "font.size": 11})

# ---- niches (module 14, section C) ----
o = ad.read_h5ad("results/xenium_crop_normalised.h5ad", backed="r").obs.copy()
o = o[o.cell_type_broad != "Noise"]
BROAD = {"Fibroblasts": "fibroblast", "Pericytes": "pericyte", "Endothelial": "endothelial", "Lymphoid": "T/NK",
         "B": "B/plasma", "Plasma": "B/plasma", "Myeloid": "myeloid", "Cholangio": "cholangiocyte"}
o["type"] = [("hepatocyte/tumour" if t.startswith("Hep") else BROAD[t]) for t in o.cell_type_broad.astype(str)]
xy = o[["x_um", "y_um"]].values
types = sorted(o.type.unique())
code = pd.Categorical(o.type, categories=types).codes
nn20 = NearestNeighbors(n_neighbors=21).fit(xy).kneighbors(xy, return_distance=False)[:, 1:]
comp = np.zeros((len(o), len(types)))
np.add.at(comp, (np.repeat(np.arange(len(o)), 20), code[nn20].ravel()), 1 / 20)
o["niche"] = KMeans(n_clusters=6, n_init=10, random_state=0).fit(comp).labels_
counts = o.niche.value_counts()
for k, (name, _, n_expected) in NICHES.items():
    assert counts[k] == n_expected, f"niche {k} ({name}) has {counts[k]} cells, expected {n_expected}"

fib = o[o.type == "fibroblast"]
tab = (fib.groupby("niche").agg(n=("CKAP4_counts", "size"), pct=("CKAP4_counts", lambda v: 100 * (v > 0).mean()),
                                depth=("total_counts", "median"))
       .sort_values("pct", ascending=False))
print(tab.assign(name=[NICHES[k][0] for k in tab.index]).round(1).to_string())

z = pd.read_csv("results/14_enrichment.csv", index_col=0)
keys = [k for k, _ in CLASSES]
z = z.loc[keys, keys]

# ---- figure ----
fig = plt.figure(figsize=(19, 7.2))
axA = fig.add_axes([0.06, 0.22, 0.25, 0.7])
axB = fig.add_axes([0.40, 0.22, 0.27, 0.7])
axC = fig.add_axes([0.76, 0.22, 0.22, 0.7])

# A
im = axA.imshow(np.clip(z.values, -CLIP, CLIP), cmap="RdBu_r", vmin=-CLIP, vmax=CLIP)
for i in range(len(keys)):
    for j in range(len(keys)):
        v = z.values[i, j]
        axA.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=8.5,
                 color="white" if abs(v) > 0.6 * CLIP else "0.15")
names = [n for _, n in CLASSES]
axA.set_xticks(range(len(keys))); axA.set_xticklabels(names, rotation=45, ha="right", fontsize=10)
axA.set_yticks(range(len(keys))); axA.set_yticklabels(names, fontsize=10)
axA.set_xlabel("Neighbor"); axA.set_ylabel("Cell")
cb = fig.colorbar(im, ax=axA, fraction=0.046, pad=0.03, ticks=[-CLIP, -25, 0, 25, CLIP])
cb.ax.set_yticklabels([f"≤−{CLIP}", "−25", "0", "25", f"≥{CLIP}"])
cb.set_label("Enrichment z-score (clipped at ±50)", fontsize=10)

# B
x, y = o.x_um.values, o.y_um.values
for k, (name, col, _) in NICHES.items():
    m = (o.niche == k).values
    axB.scatter(x[m], y[m], s=PT, color=col, linewidths=0, rasterized=True)
axB.set_xlim(-50, 4550); axB.set_ylim(4550, -50); axB.set_aspect("equal")
axB.set_xticks(range(0, 4501, 1000)); axB.set_yticks(range(0, 4501, 1000))
axB.set_xlabel("x (µm)"); axB.set_ylabel("y (µm)"); axB.tick_params(labelsize=9.5)
axB.legend(handles=[Line2D([], [], ls="", marker="o", ms=7, color=c, label=f"{n} ({counts[k]:,})")
                    for k, (n, c, _) in NICHES.items()],
           loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=3, fontsize=9.5, frameon=False,
           columnspacing=1.0, handletextpad=0.1)

# C: horizontal bars, highest first; fibroblast n and median depth written next to each bar
yy = np.arange(len(tab))
axC.barh(yy, tab.pct, color=[NICHES[k][1] for k in tab.index], height=0.65, edgecolor="0.3", linewidth=0.5)
for yi, (k, r) in zip(yy, tab.iterrows()):
    axC.text(r.pct + 0.8, yi, f"{r.pct:.1f}%", va="center", fontsize=10)
    axC.text(56, yi, f"{int(r.n):,}", va="center", ha="right", fontsize=9.5, color="0.3")
    axC.text(70, yi, f"{r.depth:,.0f}", va="center", ha="right", fontsize=9.5, color="0.3")
axC.text(56, -0.75, "Fibroblasts", ha="right", va="bottom", fontsize=9, color="0.3", style="italic")
axC.text(70, -0.75, "Median\ndepth", ha="right", va="bottom", fontsize=9, color="0.3", style="italic")
axC.set_yticks(yy); axC.set_yticklabels([NICHES[k][0] for k in tab.index], fontsize=10)
axC.set_ylim(len(tab) - 0.5, -0.5); axC.set_xlim(0, 72)
axC.set_xticks(range(0, 41, 10))
axC.spines[["top", "right"]].set_visible(False)
axC.spines["bottom"].set_bounds(0, 40)
axC.set_xlabel("CKAP4-positive fibroblasts (%)")

fig.canvas.draw()
rr = fig.canvas.get_renderer(); inv = fig.transFigure.inverted()
top = max(ax.get_tightbbox(rr).transformed(inv).y1 for ax in (axA, axB, axC))
for s, ax in [("A", axA), ("B", axB), ("C", axC)]:
    fig.text(ax.get_tightbbox(rr).transformed(inv).x0 - 0.01, top + 0.01, s, fontsize=20, fontweight="bold",
             ha="left", va="bottom")

fig.savefig(f"{OUT}.svg", bbox_inches="tight", dpi=300)
fig.savefig(f"{OUT}.png", dpi=300, bbox_inches="tight")
print("Saved", f"{OUT}.svg", "and", f"{OUT}.png")
