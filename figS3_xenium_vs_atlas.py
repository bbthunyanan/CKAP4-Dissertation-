# Supplementary Figure S3. Transcripts per cell, genes per cell and cell area in the Xenium section compared with the
# scRNA-seq atlas.
#   (A) transcripts (Xenium) / UMIs (atlas) per cell  (B) genes detected per cell  (C) Xenium cell area
# Needs results/xenium_crop_normalised.h5ad (module 12) and results/atlas_mini_clustered.h5ad (module 4).
# Run from anywhere: python scripts/python/figS3_xenium_vs_atlas.py
import os
from pathlib import Path

import anndata as ad
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FixedLocator, NullLocator

os.chdir(Path(__file__).resolve().parents[2])   # workshop folder

OUT = "results/figS3_xenium_vs_atlas"
XEN, ATL = "#c2185b", "0.45"
plt.rcParams.update({"svg.fonttype": "none", "font.size": 11})

xe = ad.read_h5ad("results/xenium_crop_normalised.h5ad", backed="r")
xo = xe.obs
at = ad.read_h5ad("results/atlas_mini_clustered.h5ad")
C = at.layers["counts"]
at_umis = np.asarray(C.sum(1)).ravel()
at_genes = np.asarray((C > 0).sum(1)).ravel()
n_panel, n_atlas_genes = 4998, at.n_vars   # Xenium Prime 5K; the matrix here ships only 539 of its genes,
# but total_counts and n_genes are over the full panel (README)
print(f"Xenium: {len(xo):,} cells, {n_panel:,} genes in panel; median {xo.total_counts.median():.0f} transcripts, "
      f"{xo.n_genes.median():.0f} genes, {xo.area_um2.median():.1f} µm²")
print(f"Atlas: {len(at_umis):,} cells, {n_atlas_genes:,} genes; median {np.median(at_umis):.0f} UMIs, "
      f"{np.median(at_genes):.0f} genes")


def hist(ax, data, colours, labels, lo, hi, ticks, xlabel):
    bins = np.logspace(np.log10(lo), np.log10(hi), 70)
    for v, col, lab in zip(data, colours, labels):
        v = np.clip(v, lo, hi)
        w = np.full(len(v), 100 / len(v))                       # % of cells, so both data sets are comparable
        ax.hist(v, bins=bins, weights=w, color=col, alpha=0.45, label=lab)
        ax.hist(v, bins=bins, weights=w, histtype="step", color=col, lw=1.2)
        m = np.median(v)
        ax.axvline(m, color=col, ls="--", lw=1.2)
    ax.set_xscale("log")
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.set_xticklabels([f"{t:,}" for t in ticks])
    ax.set_xlim(lo, hi); ax.set_xlabel(xlabel); ax.set_ylabel("Cells (%)")
    ax.spines[["top", "right"]].set_visible(False)


fig, axs = plt.subplots(1, 3, figsize=(17, 4.8), gridspec_kw=dict(wspace=0.28))
labs = [f"Xenium section (n = {len(xo):,} cells; {n_panel:,}-gene panel)",
        f"scRNA-seq atlas (n = {len(at_umis):,} cells; {n_atlas_genes:,} genes)"]
hist(axs[0], [xo.total_counts.values, at_umis], [XEN, ATL], labs, 20, 60000,
     [100, 1000, 10000], "Transcripts (Xenium) or UMIs (atlas) per cell")
hist(axs[1], [xo.n_genes.values, at_genes], [XEN, ATL], labs, 10, 10000,
     [10, 100, 1000, 10000], "Genes detected per cell")
hist(axs[2], [xo.area_um2.values], [XEN], labs[:1], 10, 1000, [10, 30, 100, 300, 1000], "Cell area (µm²)")

# median labels
for ax, vals, fmt in [(axs[0], [xo.total_counts.median(), np.median(at_umis)], "{:,.0f}"),
                      (axs[1], [xo.n_genes.median(), np.median(at_genes)], "{:,.0f}"),
                      (axs[2], [xo.area_um2.median()], "{:,.0f} µm²")]:
    top = ax.get_ylim()[1] * 1.22                                # headroom so labels sit above the bars
    ax.set_ylim(0, top)
    for v, col in zip(vals, [XEN, ATL]):
        ax.text(v * 1.06, top * 0.985, "median\n" + fmt.format(v), color=col, fontsize=9.5, va="top", ha="left")
for ax, t in zip(axs, ["Transcripts per cell", "Genes per cell", "Cell area (Xenium)"]):
    ax.set_title(t, fontsize=11)
fig.legend(handles=axs[0].get_legend_handles_labels()[0], labels=labs, loc="lower center", ncol=2,
           bbox_to_anchor=(0.5, -0.08), frameon=False, fontsize=10)

fig.canvas.draw()
rr = fig.canvas.get_renderer(); inv = fig.transFigure.inverted()
top = max(ax.get_tightbbox(rr).transformed(inv).y1 for ax in axs)
for s, ax in zip("ABC", axs):
    fig.text(ax.get_tightbbox(rr).transformed(inv).x0 - 0.005, top + 0.01, s, fontsize=20, fontweight="bold",
             ha="left", va="bottom")

fig.savefig(f"{OUT}.svg", bbox_inches="tight")
fig.savefig(f"{OUT}.png", dpi=300, bbox_inches="tight")
print("Saved", f"{OUT}.svg", "and", f"{OUT}.png")
