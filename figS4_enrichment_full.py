# Supplementary Figure S4. Full neighborhood enrichment matrix (unclipped z-scores).
# Same data and order as Figure 7A (results/14_enrichment.csv from module 14), without clipping. The color scale is
# symmetric-log (linear within ±10) so that both small and very large z-scores stay readable; every cell is labeled.
# Run from anywhere: python scripts/python/figS4_enrichment_full.py
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import SymLogNorm

os.chdir(Path(__file__).resolve().parents[2])   # workshop folder

OUT = "results/figS4_enrichment_full"
CLASSES = [("hepatocyte/tumour", "Hepatocyte/tumor"), ("cholangiocyte", "Cholangiocyte"),
           ("fibroblast", "Fibroblast"), ("pericyte", "Pericyte"), ("endothelial", "Endothelial"),
           ("myeloid", "Myeloid"), ("T/NK", "T/NK"), ("B/plasma", "B/plasma")]
plt.rcParams.update({"svg.fonttype": "none", "font.size": 11})

z = pd.read_csv("results/14_enrichment.csv", index_col=0)
keys = [k for k, _ in CLASSES]
z = z.loc[keys, keys]
lim = float(np.ceil(np.abs(z.values).max() / 50) * 50)
print(f"z from {z.values.min():.1f} to {z.values.max():.1f}; color limit ±{lim:.0f}")

fig, ax = plt.subplots(figsize=(8.6, 7.2))
norm = SymLogNorm(linthresh=10, linscale=1, vmin=-lim, vmax=lim, base=10)
im = ax.imshow(z.values, cmap="RdBu_r", norm=norm)
for i in range(len(keys)):
    for j in range(len(keys)):
        v = z.values[i, j]
        ax.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=9,
                color="white" if abs(v) > 60 else "0.15")
names = [n for _, n in CLASSES]
ax.set_xticks(range(len(keys))); ax.set_xticklabels(names, rotation=45, ha="right")
ax.set_yticks(range(len(keys))); ax.set_yticklabels(names)
ax.set_xlabel("Neighbor"); ax.set_ylabel("Cell")
ticks = [-lim, -100, -10, 0, 10, 100, lim]
cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03, ticks=ticks)
cb.ax.set_yticklabels([f"{t:.0f}" for t in ticks])
cb.set_label("Enrichment z-score (symmetric log scale)")
fig.tight_layout()
fig.savefig(f"{OUT}.svg", bbox_inches="tight")
fig.savefig(f"{OUT}.png", dpi=300, bbox_inches="tight")
print("Saved", f"{OUT}.svg", "and", f"{OUT}.png")
