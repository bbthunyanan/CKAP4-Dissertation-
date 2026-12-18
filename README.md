# CKAP4 in hepatocellular carcinoma: single-cell and spatial transcriptomics

Analysis code for the BSc Biomedical Science dissertation *"How is CKAP4 associated with matrix-producing cancer-associated fibroblasts in hepatocellular carcinoma, and what might this mean for tumour progression? A single-cell and spatial transcriptomic study"*.

**Author:** Thunyanan Nithakorn, King's College London, 2026  
**Supervisor:** Dr. Cheng Zhang

## General info

CKAP4 has been proposed as a therapeutic target in liver cancer, but it is not clear which cells in the tumour express it. Using a published single-cell RNA-seq atlas and a Xenium spatial transcriptomics section, this project asks:

1. which cell types express CKAP4;
2. whether CKAP4 is enriched in matrix-producing cancer-associated fibroblasts (myCAFs);
3. where these cells sit in the tissue.

This repository contains the code for the single-cell analyses only. The Xenium analyses use unpublished in-house data; those scripts are not included here and are available from the group on request.

## Code

| Script | Produces |
|---|---|
| `Figure3.py` | Figure 3A–C; Tables 3–4 |
| `Figure4.py` | Figure 4A–D; Table 5 |
| `Supplementary.py` | Supplementary Methods S1; Supplementary Figure S1; Supplementary Tables S1 and S6 |
| `functions.py` | Shared functions used by the above |
| `theme.py` | Colour palette and plot styling |

Run `Figure3.py`, then `Figure4.py`, then `Supplementary.py`. Each is self-contained and reads the prepared data from `data/`; `functions.py` and `theme.py` are imported, not run directly. Outputs are written to `results/`.

Random seeds are set at the top of each script, so clustering, UMAP coordinates and metacell assignment are reproducible. Figure panels are saved as vector PDFs and assembled manually.

Figures 1, 2 and 9 are schematics drawn in BioRender and have no associated code.

## Data

No data are stored in this repository.

- **Single-cell atlas:** Xue R, Zhang Q, Cao Q, Kong R, Xiang X, Liu H, et al. Liver tumour immune microenvironment subtypes and neutrophil heterogeneity. *Nature* 612, 141–147 (2022). [doi:10.1038/s41586-022-05400-x](https://doi.org/10.1038/s41586-022-05400-x). Raw data are deposited in the Genome Sequence Archive under BioProject [PRJCA007744](https://ngdc.cncb.ac.cn/bioproject/browse/PRJCA007744). The analyses here use processed subsets prepared by the group from that deposit, not the raw data.
- **Xenium section:** an unpublished in-house Xenium dataset (Zhang lab, King's College London). The corresponding scripts are not included in this repository and are available from the group on request.

## Dependencies

Python 3.12.3.

```bash
pip install scanpy==1.11.4 anndata==0.12.2 numpy==2.2.6 pandas==2.3.1 scipy==1.16.1 \
  scikit-learn==1.7.1 harmonypy==2.1.0 umap-learn==0.5.9.post2 \
  igraph==0.11.9 leidenalg==0.10.2 matplotlib==3.10.5 statsmodels==0.14.4
```

## Acknowledgements

Analyses were adapted from teaching materials developed by Dr Cheng Zhang (King's College London).

## License

MIT license
