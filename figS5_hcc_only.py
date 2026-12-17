# HCC-only versions of Figure 3C and Figure 4B (subgroup check; the samples are part of the original analysis).
#   (A) mean CKAP4 per sample, Mu_01_MYH11 vs Fb_01_FAP, HCC tumour samples only, paired Wilcoxon
#   (B) CKAP4 vs myCAF score across fibroblast sample x cluster pseudobulks, HCC tumour samples only, Spearman
# The same statistics are also calculated for all samples and for ICC, and saved as a table for comparison.
# Reads results/09_pseudobulk.csv (module 9) and data/atlas_stroma/cells.csv.gz. Pseudobulks have >= 20 cells.
# myCAF scores are those of module 8, calculated on the whole stromal atlas; they are not re-scaled within HCC.
# Only creates new files: stops if an output already exists.
# Run from anywhere: python scripts/python/figS5_hcc_only.py
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

os.chdir(Path(__file__).resolve().parents[2])   # workshop folder

GENE = "CKAP4"
SMC, CAF = "Mu_01_MYH11", "Fb_01_FAP"
FB_COLOURS = {"Fb_01_FAP": "#c2185b", "Fb_02_CXCL12": "#ef8a17", "Fb_03_KLF4": "#8d6e63"}
OUT = "results/figS5_hcc_only"
OUTPUTS = [Path(f"{OUT}.{e}") for e in ("png", "svg", "csv")]
existing = [str(f) for f in OUTPUTS if f.exists()]
if existing:
    raise FileExistsError(f"Not overwriting {existing}; change OUT to a new name")
plt.rcParams.update({"svg.fonttype": "none", "font.size": 11})


def fmt_p(p):
    if p >= 0.001:
        return f"p = {p:.2g}"
    m, e = f"{p:.1e}".split("e")
    return f"p = {m} × 10$^{{{int(e)}}}$"


def boot_rho(df, n=5000):
    """95% bootstrap interval for rho, resampling whole patients."""
    rng = np.random.default_rng(0)
    groups = [g[["myCAF", GENE]].values for _, g in df.groupby("patient")]
    r = []
    for _ in range(n):
        v = np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
        r.append(stats.spearmanr(v[:, 0], v[:, 1])[0])
    return np.nanpercentile(r, [2.5, 97.5])


pb = pd.read_csv("results/09_pseudobulk.csv")
cells = pd.read_csv("data/atlas_stroma/cells.csv.gz", usecols=["Sample", "Cancer_type"])
pb["Cancer_type"] = pb.Sample.map(cells.drop_duplicates("Sample").set_index("Sample").Cancer_type)
assert pb.Cancer_type.notna().all()

rows, keep = [], {}
for name, d in [("All samples", pb), ("HCC", pb[pb.Cancer_type == "HCC"]), ("ICC", pb[pb.Cancer_type == "ICC"])]:
    w = d.pivot_table(index=["Sample", "patient"], columns="author_cluster", values=GENE)[[SMC, CAF]].dropna()
    f = d[d.author_cluster.str.startswith("Fb_")]
    q = f[f.author_cluster == CAF]
    rho, (lo, hi) = stats.spearmanr(f.myCAF, f[GENE])[0], boot_rho(f)
    r_in, p_in = stats.spearmanr(q.myCAF, q[GENE])
    lo_in, hi_in = boot_rho(q)
    rows.append(dict(group=name, paired_samples=len(w), paired_patients=w.index.get_level_values("patient").nunique(),
                     CAF_higher_in=int((w[CAF] > w[SMC]).sum()), median_SMC=w[SMC].median(), median_CAF=w[CAF].median(),
                     median_paired_difference=(w[CAF] - w[SMC]).median(), paired_Wilcoxon_p=stats.wilcoxon(w[CAF], w[SMC]).pvalue,
                     fibro_pseudobulks=len(f), fibro_patients=f.patient.nunique(), rho=rho, rho_lo=lo, rho_hi=hi,
                     within_CAF_n=len(q), within_CAF_patients=q.patient.nunique(), within_CAF_rho=r_in,
                     within_CAF_lo=lo_in, within_CAF_hi=hi_in, within_CAF_p=p_in))
    keep[name] = (w, f)
T = pd.DataFrame(rows).set_index("group")
print(T.T.to_string())

w, f = keep["HCC"]
h = T.loc["HCC"]
fig, (axA, axB) = plt.subplots(1, 2, figsize=(12, 5), gridspec_kw=dict(width_ratios=[1, 1.5], wspace=0.3))
for _, r in w.iterrows():
    axA.plot([0, 1], [r[SMC], r[CAF]], "-o", color="0.5", ms=4, lw=0.8)
axA.set_xticks([0, 1]); axA.set_xticklabels([f"Smooth muscle\n({SMC})", f"CAF\n({CAF})"]); axA.set_xlim(-0.3, 1.3)
axA.set_ylabel(f"Mean {GENE} per sample (log CP10K)")
top = w.values.max(); axA.set_ylim(0, top * 1.2)
axA.plot([0, 0, 1, 1], [top * 1.05, top * 1.07, top * 1.07, top * 1.05], color="k", lw=0.8)
axA.text(0.5, top * 1.085, f"n = {len(w)}, {fmt_p(h.paired_Wilcoxon_p)}", ha="center", va="bottom")
axA.text(0.98, 0.02, "paired Wilcoxon signed-rank", transform=axA.transAxes, ha="right", va="bottom", fontsize=8.5,
         style="italic", color="0.4")
axA.set_title("HCC samples only", fontsize=11)
for c, col in FB_COLOURS.items():
    s = f[f.author_cluster == c]
    axB.scatter(s.myCAF, s[GENE], s=32, color=col, edgecolors="white", linewidths=0.5, label=f"{c} (n = {len(s)})")
axB.set_xlabel("myCAF score (pseudobulk mean)"); axB.set_ylabel(f"{GENE} (pseudobulk mean, log CP10K)")
axB.set_title(f"HCC sample–cluster pseudobulks (n = {len(f)})", fontsize=11)
axB.text(0.03, 0.97, f"Spearman ρ = {h.rho:.2f}", transform=axB.transAxes, ha="left", va="top")
axB.legend(loc="lower right", fontsize=9, frameon=False, handletextpad=0.2)
for a, s in [(axA, "A"), (axB, "B")]:
    a.text(-0.12, 1.04, s, transform=a.transAxes, fontsize=20, fontweight="bold", ha="right", va="bottom")
fig.savefig(OUTPUTS[0], dpi=300, bbox_inches="tight")
fig.savefig(OUTPUTS[1], bbox_inches="tight")
T.to_csv(OUTPUTS[2], mode="x")
print("Saved", *OUTPUTS)
