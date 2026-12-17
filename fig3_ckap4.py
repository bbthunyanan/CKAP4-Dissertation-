# Figure 3. CKAP4 expression across cell types in HCC.
#   (A) UMAP of the integrated (Harmony) atlas coloured by cell type, labels on the clusters
#   (B) dot plot of CKAP4 by author cluster: clusters with >= MIN_CELLS cells, grouped stromal / tumor / immune
#   (C) mean CKAP4 per sample, Mu_01_MYH11 vs Fb_01_FAP (stromal-atlas pseudobulks), paired Wilcoxon
# Needs results/atlas_mini_clustered.h5ad (module 4) and results/09_pseudobulk.csv (module 9), and harmonypy
# (pip install --target /tmp/my_python_packages harmonypy). The Harmony UMAP repeats module 6 with the same seeds
# and is cached in results/fig3_umap_harmony.csv; delete that file to recompute it.
# Run from anywhere: python scripts/python/fig3_ckap4.py
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc
from scipy import stats

os.chdir(Path(__file__).resolve().parents[2])   # workshop folder

GENE = "CKAP4"
MIN_CELLS = 50
LINEAGES = [("Stromal", ["Fb", "Mu", "EC"]),
            ("Tumor", ["Tumor"]),
            ("Immune", ["CD4T", "CD8T", "gdT", "NK", "B", "DC", "Mono-like", "Mo", "MonoDC", "Mph", "Mast", "Neu"])]
LINEAGE_COLOURS = {"Stromal": "#8d6e63", "Tumor": "#9e9e9e", "Immune": "#5c8fbf"}
PAIR = ("Mu_01_MYH11", "Fb_01_FAP")
UMAP_CACHE = Path("results/fig3_umap_harmony.csv")
OUT = "results/fig3_ckap4"

plt.rcParams.update({"svg.fonttype": "none", "font.size": 11})

adata = sc.read_h5ad("results/atlas_mini_clustered.h5ad")
adata.obs["broad_type"] = adata.obs.author_cluster.str.split("_").str[0]

# ---- Harmony UMAP (same steps and seeds as module 6) ----
if UMAP_CACHE.exists():
    xy = pd.read_csv(UMAP_CACHE, index_col=0).loc[adata.obs_names].values
else:
    sys.path.insert(0, "/tmp/my_python_packages")
    import harmonypy
    ho = harmonypy.run_harmony(adata.obsm["X_pca"][:, :30], adata.obs, "patient", random_state=0)
    Z = np.asarray(ho.Z_corr)
    Z = Z if Z.shape[0] == adata.n_obs else Z.T
    h = sc.AnnData(obs=adata.obs[[]].copy(), obsm={"X_pca": Z})
    sc.pp.neighbors(h, n_neighbors=15, use_rep="X_pca", random_state=0)
    sc.tl.umap(h, random_state=0)
    xy = h.obsm["X_umap"]
    pd.DataFrame(xy, index=adata.obs_names, columns=["UMAP1", "UMAP2"]).to_csv(UMAP_CACHE)
adata.obsm["X_umap_harmony"] = xy

# ---- Dot plot rows: size filter and lineage order ----
n = adata.obs.author_cluster.value_counts()
keep = n[n >= MIN_CELLS].index
prefix = lambda c: c.split("_")[0]
order, blocks = [], []
for label, prefixes in LINEAGES:
    rows = [c for p in prefixes for c in sorted(keep) if prefix(c) == p]
    if rows:
        blocks.append((label, len(order), len(rows))); order += rows
assert set(order) == set(keep), sorted(set(keep) - set(order))
dot = adata[adata.obs.author_cluster.isin(keep)].copy()
dot.obs["author_cluster"] = dot.obs.author_cluster.astype(str)

# ---- Paired pseudobulk data ----
pb = pd.read_csv("results/09_pseudobulk.csv")
wide = pb.pivot_table(index=["Sample", "patient"], columns="author_cluster", values=GENE)
d = wide[list(PAIR)].dropna()
p = stats.wilcoxon(d[PAIR[1]], d[PAIR[0]]).pvalue
n_pairs, n_pat = len(d), d.index.get_level_values("patient").nunique()
mant, exp = f"{p:.1e}".split("e")
print(f"C: n = {n_pairs} samples from {n_pat} patients, CAF higher in {(d[PAIR[1]] > d[PAIR[0]]).sum()}, p = {p:.2g}")

# Per-cluster values for B
expr = dot[:, GENE].X
expr = np.asarray(expr.toarray() if hasattr(expr, "toarray") else expr).ravel()
summ = (pd.DataFrame({"c": dot.obs.author_cluster.values, "x": expr}).groupby("c").x
        .agg(pct=lambda v: 100 * (v > 0).mean(), mean="mean").loc[order])

# ---- Layout: A top-left, C bottom-left, B the full right column (labels | dots | legends) ----
fig = plt.figure(figsize=(15, 12.5))
TOP, BOTTOM = 0.95, 0.06
axA = fig.add_axes([0.04, 0.53, 0.50, TOP - 0.53])
axC = fig.add_axes([0.12, BOTTOM + 0.03, 0.34, 0.38])
axB = fig.add_axes([0.80, BOTTOM + 0.03, 0.05, TOP - BOTTOM - 0.03])
axS = fig.add_axes([0.88, 0.66, 0.10, 0.04])     # size legend
axK = fig.add_axes([0.885, 0.30, 0.09, 0.018])    # colour bar

# A
sc.pl.embedding(adata, basis="X_umap_harmony", color="broad_type", ax=axA, show=False, title="",
                legend_loc="on data", legend_fontsize=10, legend_fontoutline=2, size=10, frameon=True)
axA.set_xlabel("UMAP1"); axA.set_ylabel("UMAP2")

# B: one row per cluster; size = % of cells expressing, colour = mean expression
MAX_S = 320                                    # marker area (pt^2) at 100 %
size_of = lambda pct: MAX_S * pct / 100
cmap, vmax = plt.get_cmap("Reds"), summ["mean"].max()
yy = np.arange(len(order))
axB.scatter(np.zeros(len(order)), yy, s=size_of(summ.pct), c=summ["mean"], cmap=cmap, vmin=0, vmax=vmax,
            edgecolors="k", linewidths=0.4, zorder=3)
axB.set_ylim(len(order) - 0.5, -0.5); axB.set_xlim(-0.5, 0.5)
axB.set_yticks(yy); axB.set_yticklabels(order, fontsize=10.5)
axB.set_xticks([0]); axB.set_xticklabels([GENE], fontstyle="italic", fontsize=12)
for i, (label, start, size) in enumerate(blocks):
    if i:
        axB.axhline(start - 0.5, color="0.6", lw=0.6)

legend_pcts = [10, 30, 50, 70]
axS.scatter(np.arange(len(legend_pcts)), np.zeros(len(legend_pcts)), s=[size_of(v) for v in legend_pcts],
            color="0.5", edgecolors="k", linewidths=0.4)
axS.set_xlim(-0.6, len(legend_pcts) - 0.4); axS.set_ylim(-1, 1)
axS.set_xticks(range(len(legend_pcts))); axS.set_xticklabels(legend_pcts, fontsize=9.5)
axS.set_yticks([]); axS.tick_params(length=0)
for sp in axS.spines.values():
    sp.set_visible(False)
axS.set_title(f"Cells expressing\n{GENE} (%)", fontsize=10)
axS.text(0.5, -0.55, f"Only clusters with\n\u2265 {MIN_CELLS} cells shown\n({len(keep)} of {len(n)})",
         transform=axS.transAxes, ha="center", va="top", fontsize=9.5, style="italic")
axS.texts[-1].set_position((0.5, -1.6))
cb = fig.colorbar(plt.cm.ScalarMappable(norm=plt.Normalize(0, vmax), cmap=cmap), cax=axK, orientation="horizontal")
cb.ax.tick_params(labelsize=9.5)
axK.set_title("Mean expression\n(log CP10K)", fontsize=10)

# C
for _, r in d.iterrows():
    axC.plot([0, 1], [r[PAIR[0]], r[PAIR[1]]], "-o", color="0.5", ms=4, lw=0.8)
axC.set_xticks([0, 1]); axC.set_xticklabels([f"Smooth muscle\n({PAIR[0]})", f"CAF\n({PAIR[1]})"])
axC.set_xlim(-0.3, 1.3)
axC.set_ylabel(f"Mean {GENE} per sample (log CP10K)")
top = d.values.max()
axC.set_ylim(top=top * 1.2)
axC.plot([0, 0, 1, 1], [top * 1.05, top * 1.07, top * 1.07, top * 1.05], color="k", lw=0.8)
axC.text(0.5, top * 1.085, f"n = {n_pairs}, p = {mant} × 10$^{{{int(exp)}}}$", ha="center", va="bottom")
axC.text(0.98, 0.02, "paired Wilcoxon signed-rank", transform=axC.transAxes, ha="right", va="bottom",
         fontsize=8.5, style="italic", color="0.4")

# ---- Lineage side bar for B, and panel letters (placed after drawing, in figure coordinates) ----
fig.canvas.draw()
r = fig.canvas.get_renderer()
inv = fig.transFigure.inverted()
left = min(t.get_window_extent(r).x0 for t in axB.get_yticklabels())
bar_w = 0.008
x_bar = inv.transform((left, 0))[0] - 0.006 - bar_w
for label, start, size in blocks:
    (_, y_top), (_, y_bot) = inv.transform(axB.transData.transform([(0, start - 0.42), (0, start + size - 0.58)]))
    fig.patches.append(plt.Rectangle((x_bar, y_bot), bar_w, y_top - y_bot, transform=fig.transFigure,
                                     color=LINEAGE_COLOURS[label]))
    short = size < 3
    fig.text(x_bar - 0.004, (y_top + y_bot) / 2, label, rotation=0 if short else 90, ha="right", va="center",
             fontsize=10 if short else 12, fontweight="bold", color=LINEAGE_COLOURS[label])

x_left = axA.get_tightbbox(r).transformed(inv).x0          # A and C share a left edge
for s, x, ax in [("A", x_left, axA), ("C", x_left, axC), ("B", x_bar - 0.03, axB)]:
    fig.text(x, ax.get_position().y1 + 0.01, s, fontsize=20, fontweight="bold", ha="left", va="bottom")

fig.savefig(f"{OUT}.svg", bbox_inches="tight")
fig.savefig(f"{OUT}.png", dpi=300, bbox_inches="tight")
print("Saved", f"{OUT}.svg", "and", f"{OUT}.png")
