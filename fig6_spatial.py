# Figure 6. Spatial co-localization of CKAP4 and the myCAF program.
#   (A) zone maps (217.6 µm) of CKAP4, myCAF score, fibroblast fraction
#   (B) Moran's I per map, with shuffled CKAP4 as negative control
#   (C) false-positive rate of the standard vs effective-sample-size-corrected Spearman test on independent smooth maps
#   (D) CKAP4 vs myCAF score across zones with the corrected test
# Repeats module 13 step by step with the same random seed and order, so the numbers match it.
# Needs results/xenium_crop_normalised.h5ad (module 12). Takes a few minutes (200 corrected simulations).
# Run from anywhere: python scripts/python/fig6_spatial.py
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scanpy as sc
from scipy import stats
from scipy.ndimage import gaussian_filter

os.chdir(Path(__file__).resolve().parents[2])   # workshop folder

Z = 217.6
MIN_CELLS = 50
MYCAF = ["POSTN", "COL11A1", "CTHRC1", "FAP", "LRRC15", "MMP11", "THBS2", "COL10A1", "INHBA", "COL5A1", "LOXL2"]
N_SIM, N_SIM_CORR = 500, 200
OUT = "results/fig6_spatial"
plt.rcParams.update({"svg.fonttype": "none", "font.size": 11})

# ---- zones (module 13, section A) ----
xe = sc.read_h5ad("results/xenium_crop_normalised.h5ad")
o = xe.obs.copy()
o["gx"] = (o.x_um // Z).astype(int); o["gy"] = (o.y_um // Z).astype(int)
cnt = xe.layers["counts"].tocsc()
for g in ["CKAP4"] + MYCAF:
    o[g] = cnt[:, xe.var_names.get_loc(g)].toarray().ravel()
o["fib"] = o.cell_type.isin(["Fibroblasts", "T_Fibro"])
zones = o.groupby(["gx", "gy"]).agg(n=("x_um", "size"), tc=("total_counts", "sum"), fib=("fib", "mean"),
                                    tumour=("tumour_region", lambda v: (v == "tumour").mean()),
                                    **{g: (g, "sum") for g in ["CKAP4"] + MYCAF}).reset_index()
n_all = len(zones)
zones = zones[zones.n >= MIN_CELLS].copy()
for g in ["CKAP4"] + MYCAF:
    zones[g] = np.log1p(1e4 * zones[g] / zones.tc)
zsc = lambda v: (v - v.mean()) / v.std()
zones["myCAF"] = np.mean([zsc(zones[g]) for g in MYCAF], axis=0)
print(f"{n_all} zones with cells; {n_all - len(zones)} with < {MIN_CELLS} cells excluded; {len(zones)} kept")


# ---- statistics (module 13, sections B-E) ----
def morans_i(df, col):
    v = df[col].values - df[col].mean()
    pos = {(x, y): i for i, (x, y) in enumerate(zip(df.gx, df.gy))}
    num, w = 0.0, 0
    for (x, y), i in pos.items():
        for dx, dy in [(1, 0), (-1, 0), (0, 1), (0, -1)]:
            j = pos.get((x + dx, y + dy))
            if j is not None:
                num += v[i] * v[j]; w += 1
    return (len(v) / w) * num / np.sum(v ** 2)


def n_eff(df, a, b):
    xy = df[["gx", "gy"]].values.astype(float)
    ra = stats.rankdata(df[a]); rb = stats.rankdata(df[b])
    ra = (ra - ra.mean()) / ra.std(); rb = (rb - rb.mean()) / rb.std()
    d = np.ceil(np.hypot(*(xy[:, None, :] - xy[None, :, :]).transpose(2, 0, 1))).astype(int)
    n = len(df); k = d.max() + 1
    npair = np.bincount(d.ravel(), minlength=k)
    ca = np.bincount(d.ravel(), (ra[:, None] * ra[None, :]).ravel(), minlength=k) / np.maximum(npair, 1)
    cb = np.bincount(d.ravel(), (rb[:, None] * rb[None, :]).ravel(), minlength=k) / np.maximum(npair, 1)
    use = npair >= 0.01 * n
    return float(np.clip(1 + n ** 2 / np.sum(npair[use] * ca[use] * cb[use]), 3, n))


def spatial_spearman(df, a, b):
    r = stats.spearmanr(df[a], df[b])[0]
    ne = n_eff(df, a, b)
    t = abs(r) * np.sqrt((ne - 2) / (1 - r ** 2))
    return r, ne, 2 * stats.t.sf(t, ne - 2)


r_naive, p_naive = stats.spearmanr(zones.CKAP4, zones.myCAF)
moran = {c: morans_i(zones, c) for c in ["tumour", "fib", "myCAF", "CKAP4"]}
rng = np.random.default_rng(0)
sh = zones.copy(); sh["CKAP4"] = rng.permutation(sh.CKAP4.values)
moran["shuffled"] = morans_i(sh, "CKAP4")
print("Moran's I:", {k: round(v, 2) for k, v in moran.items()})

H, W = zones.gy.max() + 1, zones.gx.max() + 1
smooth_map = lambda sigma: gaussian_filter(rng.normal(size=(H, W)), sigma)[zones.gy, zones.gx]
hits = np.mean([stats.spearmanr(smooth_map(3), smooth_map(3))[1] < 0.05 for _ in range(N_SIM)])
r, ne, ps = spatial_spearman(zones, "CKAP4", "myCAF")
r2, ne2, ps2 = spatial_spearman(zones, "CKAP4", "tumour")


def sim_once():
    d = zones[["gx", "gy"]].copy(); d["a"] = smooth_map(3); d["b"] = smooth_map(3)
    return spatial_spearman(d, "a", "b")[2] < 0.05


hits2 = np.mean([sim_once() for _ in range(N_SIM_CORR)])
print(f"Simulations: standard {100 * hits:.0f}% of {N_SIM}, corrected {100 * hits2:.0f}% of {N_SIM_CORR}")
print(f"CKAP4 vs myCAF: rho = {r:.2f}, n = {len(zones)}, naive p = {p_naive:.2g}; n_eff = {ne:.0f}, p = {ps:.2g}")
print(f"CKAP4 vs tumor: rho = {r2:.2f}, n_eff = {ne2:.0f}, p = {ps2:.2g}")

# ---- figure ----
def sci(p):
    m, e = f"{p:.1e}".split("e")
    return f"{m} × 10$^{{{int(e)}}}$"


fig = plt.figure(figsize=(16, 10.5))
gs = fig.add_gridspec(2, 3, height_ratios=[1.1, 1], hspace=0.38, wspace=0.42,
                      left=0.06, right=0.97, top=0.95, bottom=0.07)

# A: three zone maps on the tissue's µm grid (y down, as in Figure 5)
extent = [0, W * Z, H * Z, 0]
mapsA = [("CKAP4", "CKAP4 (log CP10K)"), ("myCAF", "myCAF score"), ("fib", "Fibroblast fraction")]
axA = []
for i, (col, lab) in enumerate(mapsA):
    ax = fig.add_subplot(gs[0, i]); axA.append(ax)
    g = np.full((H, W), np.nan); g[zones.gy, zones.gx] = zones[col]
    im = ax.imshow(g, cmap="viridis", extent=extent, interpolation="nearest")
    ax.set_title(lab, fontsize=11)
    ax.set_xticks(range(0, 4501, 1000)); ax.set_yticks(range(0, 4501, 1000))
    ax.set_xlabel("x (µm)"); ax.set_ylabel("y (µm)" if i == 0 else "")
    ax.tick_params(labelsize=9.5)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03); cb.ax.tick_params(labelsize=9)

# B: Moran's I
axB = fig.add_subplot(gs[1, 0])
labsB = ["Tumor\nfraction", "Fibroblast\nfraction", "myCAF\nscore", "CKAP4", "CKAP4\nshuffled"]
valsB = [moran[k] for k in ["tumour", "fib", "myCAF", "CKAP4", "shuffled"]]
bars = axB.bar(range(5), valsB, color=["0.55"] * 4 + ["0.85"], edgecolor="0.3", linewidth=0.6)
for b_, v in zip(bars, valsB):
    axB.text(b_.get_x() + b_.get_width() / 2, v + 0.02, f"{v:.2f}", ha="center", va="bottom", fontsize=9.5)
axB.set_xticks(range(5)); axB.set_xticklabels(labsB, fontsize=9.5)
axB.set_ylim(0, 1.05); axB.set_ylabel("Moran's I")
axB.set_title("Spatial autocorrelation", fontsize=11)

# C: false-positive rate
axC = fig.add_subplot(gs[1, 1])
valsC = [100 * hits, 100 * hits2]
bars = axC.bar([0, 1], valsC, color=["#c2185b", "#5c8fbf"], width=0.6)
for b_, v, nrun in zip(bars, valsC, [N_SIM, N_SIM_CORR]):
    axC.text(b_.get_x() + b_.get_width() / 2, v + 1.5, f"{v:.0f}%\n({nrun} runs)", ha="center", va="bottom",
             fontsize=9.5)
axC.axhline(5, color="k", ls="--", lw=0.9)
axC.text(1.58, 5, "5%", ha="left", va="center", fontsize=9, clip_on=False)
axC.set_xticks([0, 1]); axC.set_xticklabels(["Standard\nSpearman", "Corrected\n(n$_{eff}$)"])
axC.set_xlim(-0.55, 1.55); axC.set_ylim(0, 100)
axC.set_ylabel("Runs with p < 0.05 (%)")
axC.set_title("Two independent smoothed noise maps", fontsize=11)

# D: CKAP4 vs myCAF across zones
axD = fig.add_subplot(gs[1, 2])
axD.scatter(zones.myCAF, zones.CKAP4, s=14, color="0.3", alpha=0.6, linewidths=0)
axD.set_xlabel("myCAF score (zone)"); axD.set_ylabel("CKAP4 (zone, log CP10K)")
axD.set_title(f"Zones (n = {len(zones)})", fontsize=11)
axD.text(0.97, 0.04, f"ρ = {r:.2f}\nn$_{{eff}}$ = {ne:.0f}\ncorrected p = {sci(ps)}\n(naive p = {sci(p_naive)})",
         transform=axD.transAxes, ha="right", va="bottom", fontsize=9.5)

# panel letters: A above the first map; B, C, D above their axes, all at the same offset
fig.canvas.draw()
rr = fig.canvas.get_renderer(); inv = fig.transFigure.inverted()
for s, ax in [("A", axA[0]), ("B", axB), ("C", axC), ("D", axD)]:
    bb = ax.get_tightbbox(rr).transformed(inv)
    fig.text(bb.x0 - 0.01, bb.y1 + 0.005, s, fontsize=20, fontweight="bold", ha="left", va="bottom")

fig.savefig(f"{OUT}.svg", bbox_inches="tight", dpi=300)
fig.savefig(f"{OUT}.png", dpi=300, bbox_inches="tight")
print("Saved", f"{OUT}.svg", "and", f"{OUT}.png")
