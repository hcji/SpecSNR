# SpecSNR

**SpecSNR (Spectral Signal-to-Noise Ratio): a universal, method-agnostic confidence metric for reliable metabolite annotation.**

Metabolite annotation methods typically rank candidate structures but provide limited information about the reliability of the top-ranked assignment. Inspired by the definition of signal-to-noise ratio, SpecSNR is a universal confidence metric that operates independently of the underlying annotation algorithm by quantifying the **structural specificity** of candidate score distributions. In principle, SpecSNR estimates whether a top-ranked candidate is sufficiently separated from chemically plausible alternatives to support a confident annotation.

SpecSNR consistently improves confidence estimation across spectral library matching and *in silico* annotation methods, providing complementary information beyond conventional scores, and enables the construction of high-confidence pseudo spectral libraries from large-scale untargeted metabolomics datasets.

> **Citation** — Q. Yang, H. Ji, "SpecSNR: A Universal Confidence Metric for Reliable Metabolite Annotation" (manuscript in preparation).

## Installation

Requirements: Python ≥ 3.9 with NumPy, SciPy, pandas, scikit-learn, matplotlib, RDKit (for structural fingerprints) and `ms_entropy` (for spectral similarity).

```bash
pip install numpy scipy pandas scikit-learn matplotlib rdkit ms_entropy
```

## Quick start

Compute the SpecSNR confidence score of a top-ranked annotation from its matching score and the scores/structures of the competing candidates:

```python
import numpy as np
from mass_snr._core import weighted_sem_snr
from mass_snr._fingerprint import smiles_to_fp, tanimoto_similarity

top1_score = 0.95
bg_scores  = np.array([0.60, 0.55, 0.50, 0.45, 0.40])   # background candidate scores
bg_smiles  = ["COc1ccccc1", "CCCCCCCC", "c1ccccc1", "CCN(CC)CC", "O=C(O)C1CCCCC1"]

fp_top1 = smiles_to_fp("COc1ccc(cc1)CCN")               # top-1 candidate structure
bg_dists = np.array([tanimoto_similarity(fp_top1, smiles_to_fp(s)) for s in bg_smiles])

result = weighted_sem_snr(top1_score, bg_scores, bg_dists)
print(result["snr"])    # SpecSNR confidence score (0 – 1000)
```

See [`mass_snr/demo.py`](mass_snr/demo.py) for a runnable end-to-end example (spectral library search + SpecSNR confidence).

**Key parameters** (see `mass_snr/_core.py`): `gamma` (default 2.0) controls how strongly chemical distance contributes to structural risk; `alpha` (default 10.0) concentrates the noise estimate on the highest-risk candidates; `snr_max` (default 1000) is the upper bound of the score range.

## Repository layout

```
SpecSNR/
├── mass_snr/            # SpecSNR implementation
│   ├── _core.py         #   signal / structural-risk / softmax-noise / SNR computation
│   ├── _fingerprint.py  #   Morgan fingerprints & Tanimoto similarity (RDKit)
│   ├── _api.py          #   single-function library-search API (entropy + SNR)
│   ├── demo.py          #   runnable demo
│   └── test_mass_snr.py #   unit tests
├── distance/            # spectral similarity functions (7 metrics used in the paper)
├── scripts/             # figure/table reproduction pipelines
├── supplementary/       # supplementary figure scripts, captions & merged PDF
├── analysis.zip         # LZMA-compressed archive of analysis/ (result tables, ~100 MB → 13.9 MB)
├── data.zip             # LZMA-compressed archive of data/ (input spectra, ~42 MB → 13 MB)
├── README.md
├── LICENSE              # MIT
└── .gitignore
```

## Unpacking the data archives

To keep the repository small, all analysis tables and input data are stored in two
LZMA-compressed ZIP archives (`analysis.zip`, `data.zip`). **Unpack them at the
repository root before running any reproduction script:**

```bash
# Python (recommended — works on any platform)
python -c "import zipfile; zipfile.ZipFile('analysis.zip').extractall(); zipfile.ZipFile('data.zip').extractall()"

# Linux / macOS
unzip analysis.zip && unzip data.zip

# Windows PowerShell
Expand-Archive -Path analysis.zip -DestinationPath . ; Expand-Archive -Path data.zip -DestinationPath .
```

This recreates the `analysis/` and `data/` directories with exactly the contents
listed below. The archives use **LZMA compression** (highest ratio); Windows 10/11
Explorer, 7-Zip, macOS Archive Utility and Python ≥ 3.3 can all extract them.

## Reproducing the figures & tables

> ⚠️ Unpack `analysis.zip` and `data.zip` at the repository root first (see above).

| Output | Script | Required data (included in this repository) |
|---|---|---|
| **Fig. 2** | `scripts/plot_massspecgym_figure_5Da.py` | `analysis/MassSpecGym_Matching/benchmark_5Da.csv`, `analysis/MassSpecGym_Matching/benchmark_5Da_em.csv`, `analysis/MassSpecGym_Matching/examples_5Da.npz` |
| **Fig. 3** | `scripts/plot_casmi_insilicon_tools_figure.py` | `analysis/CASMI_InSilicon/casmi_tool_benchmark.csv`, `data/CASMI/all_casmi.mgf`, `data/CASMI/converted/` |
| **Fig. 4** | `scripts/plot_gnps_deepmass_figure.py` | `analysis/GNPS_deepmass/`, `analysis/GNPS_vs_NIST23/gnps_nist_overlap.{csv,json}` |
| **Supp Fig. 1** | `supplementary/plot_supp_fig_1.py` | `data/MassSpecGym/MassSpecGym1.5_query.tsv`, `analysis/MassSpecGym_Matching/_cache/library_metadata.pkl` |
| **Supp Fig. 2** | `supplementary/plot_supp_fig_2.py` | `analysis/MassSpecGym_Matching/benchmark_{1,5,10}Da.csv` |
| **Supp Fig. 3** | `supplementary/plot_supp_fig_3.py` | `analysis/MassSpecGym_Matching/benchmark_10Da.csv` |
| **Supp Fig. 4** | `supplementary/plot_supp_fig_4.py` | `analysis/MassSpecGym_Matching/benchmark_10Da.csv` |
| **Supp Fig. 5** | `supplementary/plot_supp_fig_5.py` | `analysis/MassSpecGym_Matching/benchmark_5Da.csv` |
| **Supp Fig. 6** | `supplementary/plot_supp_fig_6.py` | `data/CASMI/all_casmi.mgf`, `data/CASMI/converted/` |
| **Supp Fig. 7** | `supplementary/plot_supp_fig_7.py` | `data/CASMI/all_casmi.mgf`, `data/CASMI/converted/` |
| **Supp Fig. 8** | `supplementary/plot_supp_fig_8.py` | `analysis/GNPS_vs_NIST23/gnps_nist_overlap.{csv,json}`, `analysis/GNPS_deepmass/GNPS_deepmass_results.csv` |
| **Supp Tables 1–5** | `scripts/make_supplementary_tables.py` | the five analysis CSVs (merged into `analysis/Supplementary_Tables.xlsx`) |

The analysis pipelines that generate the intermediate tables from raw data are also included:

- `scripts/run_massspecgym_matching.py` — MassSpecGym vs NIST23 spectral benchmark (±1/±5/±10 Da, 7 similarity metrics).
- `scripts/analyze_casmi_insilicon_tools.py` — CASMI 2022 benchmark of DeepMass / MetFrag / SIRIUS.
- `scripts/analyze_gnps_deepmass.py` — DeepMass annotation + SpecSNR filtering of the GNPS Suspect Library (pseudo spectral library construction).
- `scripts/run_gnps_nist_comparison.py` — GNPS-pseudo vs NIST23 spectral overlap analysis.
- `supplementary/make_supplementary_pdf.py` — merges the supplementary figures into `supplementary/Supplementary_Figures.pdf` (one A4 page per figure with captions).

## Data notes

Only the data strictly required to reproduce the figures and tables is distributed
with this repository, stored as the LZMA-compressed archives `analysis.zip` and
`data.zip` (uncompressed ~140 MB). The following raw/external datasets are **not**
redistributed; the affected steps either use pre-computed caches included here or
require the user to obtain the data from the original sources:

| Dataset | Usage | Status in this repository |
|---|---|---|
| NIST23 preprocessed spectral library (`preprocessed_spectrums.npy`, ~3.4 GB) | re-running `run_massspecgym_matching.py`, `run_gnps_nist_comparison.py`, Supp Fig. 1 from scratch | not included — Supp Fig. 1 uses the bundled metadata cache `analysis/MassSpecGym_Matching/_cache/library_metadata.pkl` |
| GNPS Suspect Library (`GNPS-SUSPECTLIST.mgf`, ~364 MB) | re-running the DeepMass annotation pipeline | not included — results are included in `analysis/GNPS_deepmass/` |
| MassSpecGym v1.5 full dataset (`MassSpecGym1.5.tsv`, ~250 MB) | re-processing the query set | not included — processed query set `data/MassSpecGym/MassSpecGym1.5_query.tsv` is included |
| ALL_GNPS cleaned library (`ALL_GNPS_cleaned_enriched.csv`, ~1 GB) | Fig. 4 scaffold/coverage analyses | not included — parsed caches in `analysis/GNPS_deepmass/_cache/` are included |

## License

This project is licensed under the MIT License — see [LICENSE](LICENSE).
