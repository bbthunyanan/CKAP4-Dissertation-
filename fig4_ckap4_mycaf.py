# Figure 4. Association of CKAP4 with the myCAF program.
#   (A) CKAP4 vs myCAF score across single fibroblasts (Spearman)
#   (B) the same across sample x cluster pseudobulks (module 9), colored by fibroblast cluster
#   (C) top 25 genes correlated with CKAP4 across metacells (module 10)
#   (D) correlations of selected genes with CKAP4: all metacells, after cluster-mean subtraction, CAF-seeded only
# Needs results/atlas_stroma_scored.h5ad (module 8) and results/09_pseudobulk.csv (module 9).
# Metacells repeat module 10 with the same seeds; the correlations are cached in results/fig4_metacell_rho.csv
# (delete it to recompute).
# Run from anywhere: python scripts/python/fig4_ckap4_mycaf.py
import os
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
FB_COLOURS = {"Fb_01_FAP": "#c2185b", "Fb_02_CXCL12": "#ef8a17", "Fb_03_KLF4": "#8d6e63"}
N_TOP = 25
# Collagen-processing genes highlighted in C: collagen TF (CREB3L1), ER chaperones/modifiers and cross-linkers
PROCESSING = {"CREB3L1", "RCN3", "FKBP10", "P4HB", "PLOD2", "P3H1", "LOX", "SERPINH1", "PCOLCE"}
SELECTED = [("Collagen &\nprocessing", ["COL1A1", "COL5A1", "COL1A2", "CREB3L1", "RCN3"]),
            ("ER sheet", ["RRBP1"]),
            ("ER tubule", ["RTN4", "ATL3", "REEP5"]),
            ("Smooth muscle", ["ACTA2", "MYH11"]),
            ("Negative control", ["ACTB"])]
D_SERIES = [("rho", "All metacells", "0.35"),
            ("rho_w", "Cluster mean subtracted", "#5c8fbf"),
            ("rho_fap", "CAF-seeded metacells", "#c2185b")]
RHO_CACHE = Path("results/fig4_metacell_rho.csv")
OUT = "results/fig4_ckap4_mycaf"

plt.rcParams.update({"svg.fonttype": "none", "font.size": 11})
fmt_p = lambda p: "p = {} × 10$^{{{}}}$".format(*[f"{p:.1e}".split("e")[0], int(f"{p:.1e}".split("e")[1])])

st = sc.read_h5ad("results/atlas_stroma_scored.h5ad")

# ---- A: single fibroblasts ----
fb = st.obs[st.obs.author_cluster.str.startswith("Fb_")].copy()
fb[GENE] = st[fb.index, GENE].X.toarray().ravel()
rho_cell = stats.spearmanr(fb.myCAF, fb[GENE])[0]

# ---- B: pseudobulks ----
pb = pd.read_csv("results/09_pseudobulk.csv")
pf = pb[pb.author_cluster.str.startswith("Fb_")]
rho_pb = stats.spearmanr(pf.myCAF, pf[GENE])[0]
q = pf[pf.author_cluster == "Fb_01_FAP"]
r_fap, p_fap = stats.spearmanr(q.myCAF, q[GENE])
print(f"A: n = {len(fb)} cells, rho = {rho_cell:.2f}")
print(f"B: n = {len(pf)} pseudobulks, rho = {rho_pb:.2f}; within Fb_01_FAP n = {len(q)} samples "
      f"({q.patient.nunique()} patients), rho = {r_fap:.2f}, p = {p_fap:.2g}")

# ---- C, D: metacells (module 10, same seeds) ----
if RHO_CACHE.exists():
    cmp = pd.read_csv(RHO_CACHE, index_col=0)
else:
    hv = st.copy()
    sc.pp.highly_variable_genes(hv, n_top_genes=1500)
    hv = hv[:, hv.var.highly_variable].copy(); sc.pp.scale(hv, max_value=10); sc.tl.pca(hv, n_comps=30, random_state=0)
    st.obsm["X_pca"] = hv.obsm["X_pca"]
    sc.pp.neighbors(st, n_neighbors=20, n_pcs=30, random_state=0)
    C = st.obsp["connectivities"].tocsr()
    rng = np.random.default_rng(0)
    seeds = rng.choice(st.n_obs, st.n_obs // 20, replace=False)
    groups = [np.r_[s, C[s].indices[np.argsort(-C[s].data)][:19]] for s in seeds]
    counts = st.layers["counts"].tocsr()
    M = np.vstack([np.asarray(counts[g].sum(0)).ravel() for g in groups])
    lib = np.array([st.obs.nCount_RNA.values[g].sum() for g in groups])
    M = np.log1p(M / lib[:, None] * 1e4)
    meta_cluster = np.array([st.obs.author_cluster.values[g][0] for g in groups])
    Mdf = pd.DataFrame(M, columns=st.var_names)
    print(f"{len(M)} metacells; {GENE} zero in {100 * (Mdf[GENE] == 0).mean():.1f}%; "
          f"{(meta_cluster == 'Fb_01_FAP').sum()} CAF-seeded")
    corr = lambda X: (lambda R: R.corrwith(R[GENE]).drop(GENE))(X.rank())
    cmp = pd.DataFrame({"rho": corr(Mdf),
                        "rho_w": corr(Mdf - Mdf.groupby(meta_cluster).transform("mean")),
                        "rho_fap": corr(Mdf[meta_cluster == "Fb_01_FAP"])})
    cmp.attrs = {}
    cmp.to_csv(RHO_CACHE)
top = cmp.rho.nlargest(N_TOP)
print("C: top 5", top.head().round(2).to_dict())
sel = [g for _, gs in SELECTED for g in gs]
print("D:\n", cmp.loc[sel, ["rho", "rho_w", "rho_fap"]].round(2).to_string())

# ---- Figure ----
fig = plt.figure(figsize=(15, 11))
gs = fig.add_gridspec(2, 2, width_ratios=[1, 1.15], height_ratios=[1, 1.35], wspace=0.32, hspace=0.32,
                      left=0.07, right=0.97, top=0.95, bottom=0.06)
axA, axB = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])
axC, axD = fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])

# A
axA.scatter(fb.myCAF, fb[GENE], s=3, color="0.35", alpha=0.25, linewidths=0, rasterized=True)
axA.set_xlabel("myCAF score"); axA.set_ylabel(f"{GENE} (log CP10K)")
axA.set_title(f"Single fibroblasts (n = {len(fb):,})", fontsize=11)
axA.text(0.03, 0.97, f"Spearman ρ = {rho_cell:.2f}", transform=axA.transAxes, ha="left", va="top")

# B
for c, col in FB_COLOURS.items():
    s = pf[pf.author_cluster == c]
    axB.scatter(s.myCAF, s[GENE], s=28, color=col, edgecolors="white", linewidths=0.5, label=f"{c} (n = {len(s)})")
axB.set_xlabel("myCAF score (pseudobulk mean)"); axB.set_ylabel(f"{GENE} (pseudobulk mean, log CP10K)")
axB.set_title(f"Sample–cluster pseudobulks (n = {len(pf)})", fontsize=11)
axB.text(0.03, 0.97, f"Spearman ρ = {rho_pb:.2f}", transform=axB.transAxes, ha="left", va="top")
axB.legend(loc="lower right", fontsize=9, frameon=False, handletextpad=0.2)

# C
kind = np.where(top.index.str.startswith("COL"), "#8d6e63", np.where(top.index.isin(PROCESSING), "#c4a99c", "0.75"))
y = np.arange(len(top))
axC.barh(y, top.values, color=kind, height=0.75)
axC.set_yticks(y); axC.set_yticklabels(top.index, fontsize=9.5, fontstyle="italic")
axC.set_ylim(len(top) - 0.4, -0.6)
axC.set_xlim(0, 1); axC.set_xlabel(f"Spearman ρ with {GENE} (metacells)")
axC.set_title(f"Top {N_TOP} {GENE}-correlated genes", fontsize=11)
axC.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=c) for c in ("#8d6e63", "#c4a99c", "0.75")],
           labels=["Collagen", "Collagen processing", "Other"], loc="lower right", fontsize=8.5, frameon=False,
           handlelength=1.0, handletextpad=0.4, borderaxespad=0.2)

# D: grouped horizontal bars, genes grouped by category with a gap between categories
rows, ylab, yy, cat_pos, pos = [], [], [], [], 0.0
for cat, genes in SELECTED:
    start = pos
    for g in genes:
        rows.append(g); yy.append(pos); pos += 1
    cat_pos.append((cat, start, pos - 1)); pos += 0.6
yy = np.array(yy); h = 0.26
for k, (col_name, lab, colr) in enumerate(D_SERIES):
    axD.barh(yy + (k - 1) * h, cmp.loc[rows, col_name].values, height=h, color=colr, label=lab)
axD.axvline(0, color="k", lw=0.8)
axD.set_yticks(yy); axD.set_yticklabels(rows, fontstyle="italic", fontsize=10)
axD.set_ylim(yy[-1] + 0.7, -0.7); axD.set_xlim(-0.6, 1)
axD.set_xlabel(f"Spearman ρ with {GENE} (metacells)")
axD.set_title("Selected genes", fontsize=11)
for cat, a, b in cat_pos:
    axD.text(1.015, (a + b) / 2, cat, transform=axD.get_yaxis_transform(), ha="left", va="center",
             fontsize=9, color="0.35", rotation=0)
    if a:
        axD.axhline(a - 0.8, color="0.85", lw=0.6)
axD.legend(loc="upper left", fontsize=9, frameon=False)

for ax in (axA, axB, axC, axD):
    ax.spines[["top", "right"]].set_visible(True)

# panel letters at a shared left edge per column and shared top per row
fig.canvas.draw()
r = fig.canvas.get_renderer(); inv = fig.transFigure.inverted()
x_left = lambda ax: ax.get_tightbbox(r).transformed(inv).x0
xl, xr = min(x_left(axA), x_left(axC)), min(x_left(axB), x_left(axD))
for s, x, ax in [("A", xl, axA), ("B", xr, axB), ("C", xl, axC), ("D", xr, axD)]:
    fig.text(x - 0.01, ax.get_tightbbox(r).transformed(inv).y1 + 0.005, s, fontsize=20, fontweight="bold",
             ha="left", va="bottom")

fig.savefig(f"{OUT}.svg", bbox_inches="tight", dpi=300)
fig.savefig(f"{OUT}.png", dpi=300, bbox_inches="tight")
print("Saved", f"{OUT}.svg", "and", f"{OUT}.png")
