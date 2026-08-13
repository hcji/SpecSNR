"""
plot_supp_fig_1.py
===================
Supplementary Figure 1: MassSpecGym 谱匹配 benchmark 流程概览与数据集统计
（按 v1 新 pipeline run_massspecgym_matching.py 重绘）.

Panel a: Flow chart of the new matching pipeline
Panel b: Number of spectra (query vs NIST23 library)
Panel c: Unique short InChIKey count
Panel d: Precursor m/z distribution
Panel e: Collision energy distribution

Query = MassSpecGym1.5_query.tsv (19,555 spectra)
Library = NIST23 预处理器谱库 preprocessed_spectrums.npy (779,844 spectra)

All statistics computed directly from the data files — no hard-coded values.
Library metadata (npy) 解析结果缓存到 analysis/MassSpecGym_Matching/_cache/.
"""

import os
import pickle
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from collections import Counter
from scipy.stats import gaussian_kde

# ── Paths ──────────────────────────────────────────────────────────────
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.dirname(SCRIPT_DIR)
DATA_DIR = os.path.join(BASE_DIR, 'data', 'MassSpecGym')
QUERY_FILE = os.path.join(DATA_DIR, 'MassSpecGym1.5_query.tsv')
LIBRARY_NPY = r"D:\DeepMASS2_Data_Processing\Datasets\preprocessed_spectrums.npy"
LIBRARY_CACHE = os.path.join(BASE_DIR, "analysis", "MassSpecGym_Matching", "_cache",
                             "library_metadata.pkl")
OUTPUT_PDF = os.path.join(SCRIPT_DIR, 'plot_supp_fig_1.pdf')
OUTPUT_PNG = os.path.join(SCRIPT_DIR, 'plot_supp_fig_1.png')

# ── Nature-like style ──────────────────────────────────────────────────
plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
    'font.size': 7,
    'axes.titlesize': 8,
    'axes.labelsize': 7,
    'xtick.labelsize': 6,
    'ytick.labelsize': 6,
    'legend.fontsize': 6,
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'savefig.pad_inches': 0.05,
    'axes.linewidth': 0.5,
    'xtick.major.width': 0.5,
    'ytick.major.width': 0.5,
    'xtick.major.size': 3,
    'ytick.major.size': 3,
    'xtick.minor.width': 0.3,
    'ytick.minor.width': 0.3,
    'xtick.minor.size': 1.5,
    'ytick.minor.size': 1.5,
})

# ── Color palette ──────────────────────────────────────────────────────
QUERY_COLOR = '#E64B35'
LIBRARY_COLOR = '#4DBBD5'
PAIRED_COLORS = [QUERY_COLOR, LIBRARY_COLOR]
QUERY_LABEL = 'Query'
LIBRARY_LABEL = 'Library (NIST23)'

# ── Flow chart box colors ──────────────────────────────────────────────
STEP_FC = {1: '#E8F0FE', 2: '#E6F5E6', 3: '#FFF3E0', 4: '#FCE4EC', 5: '#EDE7F6'}
STEP_EC = {1: '#8CB0D4', 2: '#7CB87C', 3: '#E0A860', 4: '#D4889E', 5: '#9A8CBC'}


def add_panel_label(ax, label, x=-0.12, y=1.04):
    """Add a bold panel label outside the top-left corner of an axes."""
    ax.text(x, y, label, transform=ax.transAxes,
            fontsize=11, fontweight='bold', ha='left', va='bottom')


# ========================================================================
# DATA LOADING
# ========================================================================

def load_tsv(filepath):
    """Load a TSV file and report size."""
    bname = os.path.basename(filepath)
    print(f"  Loading {bname} ...", end=' ', flush=True)
    df = pd.read_csv(filepath, sep='\t')
    print(f"{len(df):,} rows x {len(df.columns)} cols")
    return df


def load_library_metadata():
    """解析 NIST23 预处理器谱库 npy 的元数据（adduct / precursor_mz / short_ik /
    collision_energy / ionmode / smiles），缓存到 pkl 避免重复解析 (~2 min)。"""
    if os.path.exists(LIBRARY_CACHE):
        with open(LIBRARY_CACHE, "rb") as f:
            meta = pickle.load(f)
        print(f"  Library metadata 从缓存加载: {len(meta):,} 条")
        return meta

    print(f"  Loading library from: {LIBRARY_NPY}")
    data = np.load(LIBRARY_NPY, allow_pickle=True)
    n_total = len(data)
    print(f"  Loaded {n_total:,} entries, extracting metadata ...")

    meta = []
    for i in range(n_total):
        s = data[i]
        md = s.metadata
        adduct = (md.get("adduct", "") or "").strip()
        try:
            pmz = float(md.get("precursor_mz", 0.0) or 0.0)
        except (TypeError, ValueError):
            pmz = 0.0
        ik = (md.get("inchikey", "") or "").strip()
        short_ik = ik.split("-")[0].upper()[:14] if ik else ""
        ce_raw = md.get("collision_energy", None)
        try:
            ce = float(ce_raw) if ce_raw not in (None, "", "N/A") else np.nan
        except (TypeError, ValueError):
            ce = np.nan
        ionmode = (md.get("ionmode", "") or "").strip()
        meta.append({"adduct": adduct, "precursor_mz": pmz,
                     "short_ik": short_ik, "collision_energy": ce,
                     "ionmode": ionmode})
        if (i + 1) % 200000 == 0:
            print(f"    {i+1:,}/{n_total:,} ...")

    os.makedirs(os.path.dirname(LIBRARY_CACHE), exist_ok=True)
    with open(LIBRARY_CACHE, "wb") as f:
        pickle.dump(meta, f, protocol=4)
    print(f"  Library metadata 已缓存: {LIBRARY_CACHE}")
    return meta


print("=" * 60)
print("MassSpecGym v1.5 — Supplementary Figure 1 (new pipeline)")
print("=" * 60)

dfQ = load_tsv(QUERY_FILE)
lib_meta = load_library_metadata()

# ── Derived statistics (compute directly, never hard-code) ─────────────
nQ = len(dfQ)
nL = len(lib_meta)
sikQ = dfQ['short_inchikey'].nunique()
sikL = len(set(m["short_ik"] for m in lib_meta if m["short_ik"]))
pmzQ = dfQ['precursor_mz'].values.astype(float)
pmzL = np.array([m["precursor_mz"] for m in lib_meta], dtype=float)
ceQ = dfQ['collision_energy'].dropna().values.astype(float)
ceL = np.array([m["collision_energy"] for m in lib_meta if not np.isnan(m["collision_energy"])],
               dtype=float)

print(f"\n  Query:   {nQ:,} spectra | {sikQ:,} short InChIKeys | "
      f"pmz [{pmzQ.min():.1f}, {pmzQ.max():.1f}]")
print(f"  Library: {nL:,} spectra | {sikL:,} short InChIKeys | "
      f"pmz [{pmzL[pmzL > 0].min():.1f}, {pmzL.max():.1f}]")
print(f"  Collision energy range — query: [{ceQ.min():.1f}, {ceQ.max():.1f}], "
      f"library: [{np.nanmin(ceL):.1f}, {np.nanmax(ceL):.1f}]")

# ========================================================================
# FIGURE LAYOUT
# ========================================================================

fig = plt.figure(figsize=(8.5, 8.5))

# Outer: left (flow chart) + right (stats panels stacked, 4 rows)
gs_outer = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.0], wspace=0.32,
                            left=0.04, right=0.98, top=0.975, bottom=0.06)

# ── Panel A: flow chart ────────────────────────────────────────────────
ax_a = fig.add_subplot(gs_outer[0])
ax_a.set_xlim(0, 10)
ax_a.set_ylim(4.8, 34.0)
ax_a.axis('off')
# ── Panels B–E (4 rows): stats ─────────────────────────────────────────
gs_right = gs_outer[1].subgridspec(4, 1, hspace=0.70)
ax_b = fig.add_subplot(gs_right[0])
ax_c = fig.add_subplot(gs_right[1])
ax_d = fig.add_subplot(gs_right[2])
ax_e = fig.add_subplot(gs_right[3])

# ========================================================================
# PANEL A — Flow chart（重点: 数据来源处理 process_massspecgym.py;
#           匹配与置信度流程合并为一步）
# ========================================================================

def draw_flow_box(ax, x, y, w, h, lines, fc, ec='#555555', fs=6.0, z=2):
    """Draw a rounded rectangle with multi-line text."""
    box = FancyBboxPatch(
        (x - w/2, y - h/2), w, h,
        boxstyle="round,pad=0.12,rounding_size=0.25",
        facecolor=fc, edgecolor=ec, linewidth=0.8, zorder=z
    )
    ax.add_patch(box)
    n = len(lines)
    for i, (txt, wt) in enumerate(lines):
        fy = y + (n - 1) * 0.40 / 2 - i * 0.40
        ax.text(x, fy, txt, ha='center', va='center',
                fontsize=fs, fontweight=wt, color='#222222', zorder=z + 1)

def draw_arrow(ax, x1, y1, x2, y2, color='#777777', lw=0.8):
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle='->', color=color, lw=lw,
                                connectionstyle='arc3,rad=0'),
                zorder=0)

# Title
ax_a.text(5, 33.2, 'MassSpecGym Data Processing & Matching Pipeline',
          ha='center', va='center', fontsize=9, fontweight='bold')

# ── 数据来源处理（process_massspecgym.py）──

# Input
draw_flow_box(ax_a, 5, 30.6, 7.4, 1.0,
              [('MassSpecGym1.5.tsv', 'bold'),
               ('raw spectra with SMILES, peaks, adduct & instrument info', 'normal')],
              '#F8F8F8', '#BBBBBB', fs=6.0)

# Step 1: SMILES → InChIKey
draw_arrow(ax_a, 5, 30.1, 5, 28.3)
draw_flow_box(ax_a, 5, 27.3, 7.4, 1.15,
              [('Step 1  ─  SMILES → InChIKey Standardization', 'bold'),
               ('RDKit full InChIKey; add full / short columns', 'normal')],
              STEP_FC[1], STEP_EC[1], fs=6.0)

# Step 2: dominant adduct + top-50 peaks
draw_arrow(ax_a, 5, 26.7, 5, 24.9)
draw_flow_box(ax_a, 5, 23.9, 7.4, 1.15,
              [('Step 2  ─  Adduct & Peak Filtering', 'bold'),
               ('keep dominant adduct per short InChIKey;',
                'normal'),
               ('top-50 peaks by intensity, sorted by m/z', 'normal')],
              STEP_FC[2], STEP_EC[2], fs=6.0)

# Step 3: deduplication
draw_arrow(ax_a, 5, 23.3, 5, 21.5)
draw_flow_box(ax_a, 5, 20.5, 7.4, 1.15,
              [('Step 3  ─  Redundancy Removal', 'bold'),
               ('group by (short InChIKey, adduct); greedy cosine',
                'normal'),
               ('dedup — cosine > 0.98, 0.01 Da tolerance', 'normal')],
              STEP_FC[3], STEP_EC[3], fs=6.0)

# Step 4: query/library split
draw_arrow(ax_a, 5, 19.9, 5, 18.1)
draw_flow_box(ax_a, 5, 17.1, 7.4, 1.15,
              [('Step 4  ─  Query / Library Split', 'bold'),
               ('one representative per group → Query',
                'normal'),
               ('(random seed = 42)', 'normal')],
              STEP_FC[4], STEP_EC[4], fs=6.0)

# Intermediate output: query.tsv
draw_arrow(ax_a, 5, 16.5, 5, 14.9)
draw_flow_box(ax_a, 5, 13.9, 7.4, 1.0,
              [('MassSpecGym1.5_query.tsv', 'bold'),
               (f'{nQ:,} query spectra', 'normal')],
              '#FFCDD2', QUERY_COLOR, fs=6.0)

# ── 匹配与置信度（合并: run_massspecgym_matching.py）──

# Step 5 (merged): matching + similarity + ranking + SpecSNR
draw_arrow(ax_a, 5, 13.4, 5, 11.6)
draw_flow_box(ax_a, 5, 10.0, 7.4, 1.4,
              [('Matching & Confidence  (NIST23 library)', 'bold'),
               ('adduct match + precursor ±1/5/10 Da → 7 similarity',
                'normal'),
               ('metrics → ranking → top-1 → SpecSNR', 'normal')],
              STEP_FC[5], STEP_EC[5], fs=6.0)

# Final output
draw_arrow(ax_a, 5, 9.2, 5, 7.6)
draw_flow_box(ax_a, 5, 6.6, 7.4, 1.0,
              [('benchmark_{1,5,10}Da.csv', 'bold'),
               ('per-query × 7 metrics × rank / SNR / similarity', 'normal')],
              '#B2EBF2', LIBRARY_COLOR, fs=6.0)

# Panel label — top-left
add_panel_label(ax_a, 'a', x=0.01, y=1.01)

# ========================================================================
# PANEL B — Number of spectra
# ========================================================================

cats = [QUERY_LABEL, LIBRARY_LABEL]
vals_b = [nQ, nL]
bars_b = ax_b.bar(cats, vals_b, color=PAIRED_COLORS, edgecolor='white',
                  linewidth=0.3, width=0.5)
for b, v in zip(bars_b, vals_b):
    ax_b.text(b.get_x() + b.get_width()/2, b.get_height() + max(vals_b)*0.01,
              f'{v:,}', ha='center', va='bottom', fontsize=7.5, fontweight='bold')
ax_b.set_ylabel('Number of spectra')
ax_b.spines[['top', 'right']].set_visible(False)
ax_b.tick_params(axis='x', length=0)
ax_b.set_ylim(0, max(vals_b) * 1.10)
add_panel_label(ax_b, 'b')

# ========================================================================
# PANEL C — Unique short InChIKey count
# ========================================================================

vals_c = [sikQ, sikL]
bars_c = ax_c.bar(cats, vals_c, color=PAIRED_COLORS, edgecolor='white',
                  linewidth=0.3, width=0.5)
for b, v in zip(bars_c, vals_c):
    ax_c.text(b.get_x() + b.get_width()/2, b.get_height() + max(vals_c)*0.01,
              f'{v:,}', ha='center', va='bottom', fontsize=7.5, fontweight='bold')
ax_c.set_ylabel('Unique short InChIKeys')
ax_c.spines[['top', 'right']].set_visible(False)
ax_c.tick_params(axis='x', length=0)
ax_c.set_ylim(0, max(vals_c) * 1.10)
add_panel_label(ax_c, 'c')

# ========================================================================
# PANEL D — Precursor m/z distribution (KDE)
# ========================================================================

pmzL_pos = pmzL[pmzL > 0]
all_pmz = np.concatenate([pmzQ, pmzL_pos])
x_lo = float(np.percentile(all_pmz, 0.1))
x_hi = float(np.percentile(all_pmz, 99.9))
xs = np.linspace(x_lo, x_hi, 400)

for data, color, label in [
    (pmzQ, QUERY_COLOR, f'{QUERY_LABEL} (n={len(pmzQ):,})'),
    (pmzL_pos, LIBRARY_COLOR, f'{LIBRARY_LABEL} (n={len(pmzL_pos):,})'),
]:
    d = data[(data >= x_lo) & (data <= x_hi)]
    if len(d) > 2:
        kde = gaussian_kde(d)
        ys = kde(xs)
        ax_d.fill_between(xs, ys, alpha=0.22, color=color, linewidth=0)
        ax_d.plot(xs, ys, color=color, linewidth=0.8, label=label)

ax_d.set_xlabel('Precursor m/z')
ax_d.set_ylabel('Density')
ax_d.legend(frameon=False, fontsize=5.5, loc='upper right',
            handlelength=1.0, handletextpad=0.4)
ax_d.spines[['top', 'right']].set_visible(False)
ax_d.set_xlim(x_lo, x_hi)
add_panel_label(ax_d, 'd')

# ========================================================================
# PANEL E — Collision energy distribution (KDE)
# ========================================================================

all_ce = np.concatenate([ceQ, ceL])
ce_lo = float(np.nanpercentile(all_ce, 0.5))
ce_hi = float(np.nanpercentile(all_ce, 99.5))
xs_ce = np.linspace(ce_lo, ce_hi, 400)

for data, color, label in [
    (ceQ, QUERY_COLOR, f'{QUERY_LABEL} (n={len(ceQ):,})'),
    (ceL, LIBRARY_COLOR, f'{LIBRARY_LABEL} (n={len(ceL):,})'),
]:
    d = data[(data >= ce_lo) & (data <= ce_hi)]
    if len(d) > 2:
        kde = gaussian_kde(d)
        ys = kde(xs_ce)
        ax_e.fill_between(xs_ce, ys, alpha=0.22, color=color, linewidth=0)
        ax_e.plot(xs_ce, ys, color=color, linewidth=0.8, label=label)

ax_e.set_xlabel('Collision energy (eV)')
ax_e.set_ylabel('Density')
ax_e.legend(frameon=False, fontsize=5.5, loc='upper right',
            handlelength=1.0, handletextpad=0.4)
ax_e.spines[['top', 'right']].set_visible(False)
ax_e.set_xlim(ce_lo, ce_hi)
add_panel_label(ax_e, 'e')

# ========================================================================
# SAVE
# ========================================================================

print(f"\nSaving → {OUTPUT_PDF}")
for fmt, fpath in [("PDF", OUTPUT_PDF), ("PNG", OUTPUT_PNG)]:
    try:
        fig.savefig(fpath, format='pdf' if fmt == "PDF" else 'png')
        print(f"  {fmt}: {fpath}")
    except PermissionError:
        print(f"  {fmt}: permission denied (file locked), skipping.")
print("Done — plot_supp_fig_1.pdf + plot_supp_fig_1.png")

# ── Detailed summary ───────────────────────────────────────────────────
print("\n" + "=" * 60)
print("DETAILED SUMMARY")
print("=" * 60)
npeaks = dfQ['mzs'].apply(lambda x: len(str(x).split(','))).values
print(f"\n  [Query — MassSpecGym1.5_query.tsv]")
print(f"    Spectra:                  {nQ:,}")
print(f"    Unique short InChIKeys:   {sikQ:,}")
print(f"    Unique full InChIKeys:    {dfQ['full_inchikey'].nunique():,}")
print(f"    Unique SMILES:            {dfQ['smiles'].nunique():,}")
print(f"    Unique formulas:          {dfQ['formula'].nunique():,}")
print(f"    Precursor m/z:            [{pmzQ.min():.1f}, {pmzQ.max():.1f}]")
print(f"    Peaks per spectrum:       mean={npeaks.mean():.1f}")
print(f"    Adducts:                  {dict(Counter(dfQ['adduct'].dropna()))}")
print(f"    Instruments:              {dict(Counter(dfQ['instrument_type'].dropna()))}")
print(f"    Collision energy range:   [{ceQ.min():.1f}, {ceQ.max():.1f}]")

print(f"\n  [Library — NIST23 preprocessed_spectrums.npy]")
print(f"    Spectra:                  {nL:,}")
print(f"    Unique short InChIKeys:   {sikL:,}")
print(f"    Precursor m/z:            [{pmzL_pos.min():.1f}, {pmzL.max():.1f}]")
adduct_cnt = Counter(m["adduct"] for m in lib_meta if m["adduct"])
print(f"    Adducts (top 5):          {dict(adduct_cnt.most_common(5))}")
ion_cnt = Counter(m["ionmode"] for m in lib_meta if m["ionmode"])
print(f"    Ion modes:                {dict(ion_cnt)}")
print(f"    Collision energy range:   [{np.nanmin(ceL):.1f}, {np.nanmax(ceL):.1f}]")
