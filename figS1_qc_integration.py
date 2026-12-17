# Supplementary Figure S1. Quality control and integration of the scRNA-seq atlas.
#   (A) UMIs vs detected genes per cell, colored by % mitochondrial UMIs           (module 2, section B)
#   (B) % of cells flagged by the fixed and the per-sample MAD rules, by cell type  (module 2, section C)
#   (C) variance explained by the first 50 PCs                                     (module 4, section B)
#   (D) PC1 loadings: the 10 most negative and 10 most positive genes               (module 4, section B)
#   (E) UMAP before and after Harmony, colored by patient                           (module 6)
# Needs results/atlas_mini_clustered.h5ad (module 4; holds raw counts, HVGs and PCs) and harmonypy
# (pip install --target /tmp/my_python_packages harmonypy). The Harmony UMAP is cached in
# results/fig3_umap_harmony.csv, shared with fig3_ckap4.py; delete it to recompute.
# Run from anywhere: python scripts/python/figS1_qc_integration.py
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc
from matplotlib.lines import Line2D

os.chdir(Path(__file__).resolve().parents[2])   # workshop folder

OUT = "results/figS1_qc_integration"
UMAP_CACHE = Path("results/fig3_umap_harmony.csv")
N_LOAD = 10
PATIENT_COLOURS = ["#4e79a7", "#f28e2b", "#59a14f", "#e15759", "#b07aa1", "#76b7b2"]
plt.rcParams.update({"svg.fonttype": "none", "font.size": 11})

adata = sc.read_h5ad("results/atlas_mini_clustered.h5ad")
adata.obs["broad_type"] = adata.obs.author_cluster.str.split("_").str[0]

# ---- A, B: QC metrics and flags from raw counts (module 2) ----
C = adata.layers["counts"]
mt = adata.var_names.str.startswith("MT-")
o = adata.obs
o["umis"] = np.asarray(C.sum(1)).ravel()
o["genes"] = np.asarray((C > 0).sum(1)).ravel()
o["pct_mt"] = 100 * np.asarray(C[:, mt].sum(1)).ravel() / o.umis


def mad_outlier(x, nmads=3, log=False):
    v = np.log1p(x) if log else x
    med = np.median(v); mad = np.median(np.abs(v - med)) * 1.4826
    return (v < med - nmads * mad) | (v > med + nmads * mad)


flags = []
for s, d in o.groupby("Sample"):
    f = (mad_outlier(d.umis, log=True) | mad_outlier(d.genes, log=True) |
         (d.pct_mt > np.median(d.pct_mt) + 3 * 1.4826 * np.median(np.abs(d.pct_mt - np.median(d.pct_mt)))))
    flags.append(pd.Series(f.values, index=d.index))
o["mad_flag"] = pd.concat(flags).loc[o.index]
o["fixed_flag"] = (o.genes < 200) | (o.pct_mt > 20)
flag = (100 * o.groupby("broad_type")[["fixed_flag", "mad_flag"]].mean())
flag["n"] = o.broad_type.value_counts()
flag = flag.sort_values(["fixed_flag", "mad_flag"])
print(f"{len(o)} cells; median {o.umis.median():.0f} UMIs, {o.genes.median():.0f} genes, {o.pct_mt.median():.1f}% MT")
print(f"flagged: fixed {o.fixed_flag.sum()} ({100 * o.fixed_flag.mean():.1f}%), MAD {o.mad_flag.sum()} "
      f"({100 * o.mad_flag.mean():.1f}%), both {(o.fixed_flag & o.mad_flag).sum()}")
print(flag.round(1).to_string())

# ---- C, D: PCA on the module-4 HVGs ----
hv = adata[:, adata.var.highly_variable].copy()
sc.pp.scale(hv, max_value=10)
sc.tl.pca(hv, n_comps=50)
vr = 100 * hv.uns["pca"]["variance_ratio"]
load = pd.Series(hv.varm["PCs"][:, 0], index=hv.var_names).sort_values()
loadD = pd.concat([load.head(N_LOAD), load.tail(N_LOAD)])
print(f"{adata.var.highly_variable.sum()} HVGs; PC1 {vr[0]:.1f}%, PC2 {vr[1]:.1f}%, PCs 1-30 {vr[:30].sum():.1f}%")
print("PC1 negative:", load.head(N_LOAD).index.tolist()); print("PC1 positive:", load.tail(N_LOAD).index.tolist())

# ---- E: UMAP before and after Harmony (module 6, same steps and seeds) ----
before = sc.AnnData(obs=o[["patient"]].copy(), obsm={"X_pca": adata.obsm["X_pca"][:, :30]})
sc.pp.neighbors(before, n_neighbors=15, use_rep="X_pca", random_state=0)
sc.tl.umap(before, random_state=0)
if UMAP_CACHE.exists():
    after_xy = pd.read_csv(UMAP_CACHE, index_col=0).loc[adata.obs_names].values
else:
    sys.path.insert(0, "/tmp/my_python_packages")
    import harmonypy
    ho = harmonypy.run_harmony(adata.obsm["X_pca"][:, :30], adata.obs, "patient", random_state=0)
    Z = np.asarray(ho.Z_corr); Z = Z if Z.shape[0] == adata.n_obs else Z.T
    after = sc.AnnData(obs=o[["patient"]].copy(), obsm={"X_pca": Z})
    sc.pp.neighbors(after, n_neighbors=15, use_rep="X_pca", random_state=0)
    sc.tl.umap(after, random_state=0)
    after_xy = after.obsm["X_umap"]
    pd.DataFrame(after_xy, index=adata.obs_names, columns=["UMAP1", "UMAP2"]).to_csv(UMAP_CACHE)

# ---- figure ----
fig = plt.figure(figsize=(18, 11))
gs = fig.add_gridspec(2, 3, hspace=0.42, wspace=0.42, left=0.05, right=0.97, top=0.95, bottom=0.07)
axA, axB, axC = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[0, 2])
axD = fig.add_subplot(gs[1, 0])
gsE = gs[1, 1:].subgridspec(1, 2, wspace=0.08)
axE1, axE2 = fig.add_subplot(gsE[0]), fig.add_subplot(gsE[1])

# A
order = np.argsort(o.pct_mt.values)
s = axA.scatter(o.umis.values[order], o.genes.values[order], c=o.pct_mt.values[order], s=3, cmap="viridis",
                vmin=0, vmax=30, linewidths=0, rasterized=True)
axA.set_xscale("log"); axA.set_yscale("log")
axA.axhline(200, color="k", ls="--", lw=0.8)
axA.text(0.02, 200, " 200 genes (fixed rule)", transform=axA.get_yaxis_transform(), va="bottom", fontsize=9)
from matplotlib.ticker import FixedLocator, NullLocator
for axis, ticks in [(axA.xaxis, [1000, 3000, 10000, 30000]), (axA.yaxis, [200, 500, 1000, 2000, 5000])]:
    axis.set_major_locator(FixedLocator(ticks)); axis.set_minor_locator(NullLocator())
    axis.set_ticklabels([f"{t:,}" for t in ticks])
axA.set_xlabel("UMIs per cell"); axA.set_ylabel("Genes detected per cell")
axA.set_title(f"Cells (n = {len(o):,})", fontsize=11)
cb = fig.colorbar(s, ax=axA, fraction=0.046, pad=0.03, extend="max")
cb.set_label("Mitochondrial UMIs (%)", fontsize=10)

# B
yy = np.arange(len(flag)); h = 0.38
axB.barh(yy + h / 2, flag.fixed_flag, height=h, color="#c2185b", label="Fixed (<200 genes or >20% MT)")
axB.barh(yy - h / 2, flag.mad_flag, height=h, color="#5c8fbf", label="MAD (3 MADs, per sample)")
axB.set_yticks(yy); axB.set_yticklabels([f"{t} ({int(r.n):,})" for t, r in flag.iterrows()], fontsize=9)
axB.set_ylim(-0.7, len(flag) - 0.3)
axB.set_xlabel("Cells flagged (%)")
axB.set_title("QC flags by cell type", fontsize=11)
axB.legend(loc="lower right", fontsize=9, frameon=False)
axB.spines[["top", "right"]].set_visible(False)

# C
pcs = np.arange(1, len(vr) + 1)
axC.plot(pcs, vr, "o-", ms=3.5, color="0.3", lw=1)
axC.axvline(30, color="#c2185b", ls="--", lw=0.9)
axC.text(30.8, vr.max() * 0.95, "30 PCs used\n" + f"({vr[:30].sum():.1f}% of variance)", fontsize=9,
         color="#c2185b", va="top")
axC.set_xlabel("Principal component"); axC.set_ylabel("Variance explained (%)")
axC.set_title(f"PCA on {adata.var.highly_variable.sum():,} highly variable genes", fontsize=11)
axC.spines[["top", "right"]].set_visible(False)

# D
yD = np.arange(len(loadD))
axD.barh(yD, loadD.values, color=np.where(loadD.values < 0, "#5c8fbf", "#c2185b"), height=0.7)
axD.axvline(0, color="k", lw=0.8)
axD.set_yticks(yD); axD.set_yticklabels(loadD.index, fontstyle="italic", fontsize=9)
axD.set_ylim(-0.6, len(loadD) - 0.4)
axD.set_xlabel("PC1 loading")
axD.set_title(f"PC1 loadings (top {N_LOAD} each direction)", fontsize=11)
axD.spines[["top", "right"]].set_visible(False)

# E
patients = sorted(o.patient.unique())
pcol = {p: PATIENT_COLOURS[i % len(PATIENT_COLOURS)] for i, p in enumerate(patients)}
rng = np.random.default_rng(0)
shuffle = rng.permutation(len(o))                       # draw in random order so no patient hides the others
cols = o.patient.map(pcol).values[shuffle]
for ax, xy, title in [(axE1, before.obsm["X_umap"], "Before Harmony"), (axE2, after_xy, "After Harmony")]:
    ax.scatter(xy[shuffle, 0], xy[shuffle, 1], s=2, c=cols, linewidths=0, rasterized=True)
    ax.set_xticks([]); ax.set_yticks([]); ax.set_title(title, fontsize=11)
    ax.set_xlabel("UMAP1"); ax.set_aspect("equal", adjustable="datalim")
axE1.set_ylabel("UMAP2")
axE2.legend(handles=[Line2D([], [], ls="", marker="o", ms=7, color=pcol[p],
                            label=f"{p} ({(o.patient == p).sum():,})") for p in patients],
            title="Patient", loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False, fontsize=9.5)

fig.canvas.draw()
rr = fig.canvas.get_renderer(); inv = fig.transFigure.inverted()
bb = lambda ax: ax.get_tightbbox(rr).transformed(inv)
row1 = max(bb(a).y1 for a in (axA, axB, axC)); row2 = max(bb(a).y1 for a in (axD, axE1, axE2))
for s_, ax, ytop in [("A", axA, row1), ("B", axB, row1), ("C", axC, row1), ("D", axD, row2), ("E", axE1, row2)]:
    fig.text(bb(ax).x0 - 0.01, ytop + 0.005, s_, fontsize=20, fontweight="bold", ha="left", va="bottom")

fig.savefig(f"{OUT}.svg", bbox_inches="tight", dpi=300)
fig.savefig(f"{OUT}.png", dpi=300, bbox_inches="tight")
print("Saved", f"{OUT}.svg", "and", f"{OUT}.png")
