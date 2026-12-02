#!/usr/bin/env python3
"""
plot_revision_figure_1.py
=========================
Revision Figure 1 (5 Da), panels a-d. No panel titles.

Code dependencies (parent repository packages, read-only):
  distance/   spectrum cleaning, peak matching, entropy similarity
  mass_snr/   SMILES fingerprint helper

Input data (read-only, existing under D:/SpecSNR, not duplicated):
  analysis/MassSpecGym_Matching/benchmark_5Da.csv
  analysis/MassSpecGym_Matching/benchmark_5Da_incl_not_in_library.csv
  analysis/MassSpecGym_Matching/_cache/   (shared NIST23 peaks/fingerprints)
  data/MassSpecGym/MassSpecGym1.5_query.tsv

Outputs in this folder (figures only, no intermediate files):
  plot_revision_figure_1.pdf / .png
"""

from __future__ import annotations

import argparse
import bisect
import csv
import multiprocessing as mp
import os
import pickle
import sys
import warnings
from collections import defaultdict

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from scipy.stats import kruskal, mannwhitneyu, brunnermunzel, gaussian_kde
from tqdm import tqdm

warnings.filterwarnings("ignore")

# --------------------------------------------------------------------------
# --------------------------------------------------------------------------
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.dirname(SCRIPT_DIR)
CSV_DIR = os.path.join(BASE_DIR, "analysis", "MassSpecGym_Matching")
CACHE_DIR = os.path.join(CSV_DIR, "_cache")
QUERY_FILE = os.path.join(BASE_DIR, "data", "MassSpecGym",
                          "MassSpecGym1.5_query.tsv")
TOL = 5

# repo modules (spectrum cleaning / peak matching / fingerprint)
sys.path.insert(0, SCRIPT_DIR)
sys.path.insert(0, BASE_DIR)
from distance.tools import clean_spectrum, match_peaks_in_spectra  # noqa: E402
from distance.spectral_similarity import similarity as entropy_similarity  # noqa: E402
from mass_snr._fingerprint import smiles_to_fp  # noqa: E402

TRUTH_CSV = os.path.join(CSV_DIR, f"benchmark_{TOL}Da.csv")
SCEN_CSV = os.path.join(
    CSV_DIR, f"benchmark_{TOL}Da_incl_not_in_library.csv"
)

OUT_PDF = os.path.join(SCRIPT_DIR, "plot_revision_figure_1.pdf")
OUT_PNG = os.path.join(SCRIPT_DIR, "plot_revision_figure_1.png")

GROUP_LABELS = [
    "Truth in\ncorrect",
    "Truth in\nincorrect",
    "Truth\nremoved",
    "Shuffled",
    "Truth removed\n+ shuffled",
]
# Unified red/blue/gray palette shared by panels a- (ColorBrewer RdBu,
# matching the heatmap colormap in panel b).
C_RED_DARK = "#B2182B"      # truth in - correct
C_RED_LIGHT = "#F4A582"     # truth in - incorrect
C_BLUE_DARK = "#2166AC"     # truth removed
C_GRAY = "#7F7F7F"          # shuffled
C_BLUE_LIGHT = "#92C5DE"    # truth removed + shuffled

GROUP_COLORS = [C_RED_DARK, C_RED_LIGHT, C_BLUE_DARK, C_GRAY, C_BLUE_LIGHT]

# Panel d: SNR decile groups (Q10 / Q5 / Q1).
PANEL_D_COLORS = [C_BLUE_DARK, C_GRAY, C_RED_DARK]
PANEL_D_TOP_N = 20
PANEL_D_MIN_MATCHED = 3
PANEL_D_WORKERS = max(1, min(20, (os.cpu_count() or 4) - 4))

MIN_EFFECT = 0.147       # Romano et al. negligible/small boundary
BOOTSTRAP_REPS = 500
N_Q = 10
MIN_CELL_N = 5
HEAT_VMAX = 0.8

# --------------------------------------------------------------------------
# --------------------------------------------------------------------------
plt.rcParams.update({
    "font.family":        "sans-serif",
    "font.sans-serif":    ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size":          7,
    "axes.titlesize":     8.2,
    "axes.labelsize":     7.5,
    "xtick.labelsize":    6.3,
    "ytick.labelsize":    6.5,
    "figure.dpi":         600,
    "savefig.dpi":        600,
    "savefig.bbox":       "tight",
    "savefig.pad_inches": 0.05,
    "axes.linewidth":     0.8,
    "xtick.major.width":  0.6,
    "ytick.major.width":  0.6,
    "xtick.major.size":   3,
    "ytick.major.size":   3,
})


def add_panel_label(ax, label, x=-0.13, y=1.06):
    ax.text(x, y, label, transform=ax.transAxes, fontsize=10,
            fontweight="bold", ha="left", va="top", clip_on=False)


# --------------------------------------------------------------------------
# --------------------------------------------------------------------------
def load_data():
    if not os.path.exists(TRUTH_CSV):
        raise FileNotFoundError(TRUTH_CSV)
    if not os.path.exists(SCEN_CSV):
        raise FileNotFoundError(SCEN_CSV)

    truth = pd.read_csv(TRUTH_CSV, usecols=[
        "compound_identifier", "entropy_dist", "entropy_rank",
        "entropy_snr", "smiles", "adduct", "precursor_mz", "inchikey",
    ])
    scen = pd.read_csv(SCEN_CSV, usecols=[
        "compound_identifier", "scenario", "entropy_dist", "entropy_snr",
        "top1_vs_truth_similarity", "entropy_top1_smiles",
        "adduct", "precursor_mz", "num_candidates",
    ])

    for df, cols in (
        (truth, ["entropy_dist", "entropy_snr"]),
        (scen, ["entropy_dist", "entropy_snr",
                "top1_vs_truth_similarity", "num_candidates"]),
    ):
        for c in cols:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    truth["entropy_rank"] = pd.to_numeric(truth["entropy_rank"],
                                          errors="coerce")
    return truth, scen


def build_groups(truth: pd.DataFrame, scen: pd.DataFrame):
    """Five raw-SNR arrays for panel a."""
    t = truth.dropna(subset=["entropy_snr"])
    correct = t.loc[t["entropy_rank"] == 1, "entropy_snr"].to_numpy(float)
    incorrect = t.loc[t["entropy_rank"] > 1, "entropy_snr"].to_numpy(float)

    s = scen.dropna(subset=["entropy_snr"])
    removed = s.loc[s["scenario"] == "truth_removed",
                    "entropy_snr"].to_numpy(float)
    shuffled = s.loc[s["scenario"] == "shuffled",
                     "entropy_snr"].to_numpy(float)
    removed_shuffled = s.loc[s["scenario"] == "truth_removed_shuffled",
                             "entropy_snr"].to_numpy(float)
    return [correct, incorrect, removed, shuffled, removed_shuffled]


# --------------------------------------------------------------------------
# --------------------------------------------------------------------------
class Library:
    """Read-only access to the mmap shared NIST23 cache (no matchms needed)."""

    def __init__(self, cache_dir: str):
        def _pkl(name):
            with open(os.path.join(cache_dir, name), "rb") as f:
                return pickle.load(f)

        self.adducts = _pkl("parallel_meta_adduct.pkl")
        self.sik = _pkl("parallel_meta_sik.pkl")
        self.smiles = _pkl("parallel_meta_smiles.pkl")
        self.pmz = np.load(os.path.join(cache_dir, "parallel_meta_pmz.npy"),
                           mmap_mode="r")
        self.offsets = np.load(
            os.path.join(cache_dir, "parallel_peaks_offsets.npy"),
            mmap_mode="r")
        self.mz_flat = np.load(
            os.path.join(cache_dir, "parallel_peaks_mz.npy"),
            mmap_mode="r")
        self.int_flat = np.load(
            os.path.join(cache_dir, "parallel_peaks_int.npy"),
            mmap_mode="r")
        self.fp_matrix = np.load(
            os.path.join(cache_dir, "parallel_fp_matrix.npy"),
            mmap_mode="r")
        self.fp_rows = np.load(
            os.path.join(cache_dir, "parallel_fp_rows.npy"),
            mmap_mode="r")

        groups = defaultdict(list)
        for i, a in enumerate(self.adducts):
            groups[a].append(i)
        self._pmz_sorted = {}
        self._mz_values = {}
        for a, idxs in groups.items():
            lst = sorted(((float(self.pmz[i]), i) for i in idxs),
                         key=lambda x: x[0])
            self._pmz_sorted[a] = lst
            self._mz_values[a] = [p for p, _ in lst]

    def peaks(self, i: int) -> np.ndarray:
        o = int(self.offsets[i])
        e = int(self.offsets[i + 1])
        return np.column_stack([self.mz_flat[o:e], self.int_flat[o:e]])

    def fp(self, i: int):
        row = int(self.fp_rows[i])
        return None if row < 0 else self.fp_matrix[row]

    def candidates(self, adduct: str, pmz: float, tol: float) -> list[int]:
        lst = self._pmz_sorted.get(adduct)
        if not lst:
            return []
        mz = self._mz_values[adduct]
        left = bisect.bisect_left(mz, pmz - tol)
        right = bisect.bisect_right(mz, pmz + tol)
        return [lst[k][1] for k in range(left, right)]


def load_query_map() -> dict[str, dict]:
    qmap = {}
    with open(QUERY_FILE, "r", encoding="utf-8") as f:
        reader = csv.reader(f, delimiter="\t")
        next(reader)
        for row in reader:
            if len(row) < 11:
                continue
            try:
                pmz = float(row[9])
            except ValueError:
                pmz = 0.0
            qmap[row[0]] = {
                "mzs": row[1], "intensities": row[2], "smiles": row[3],
                "sik": row[5], "pmz": pmz, "adduct": row[10].strip(),
            }
    return qmap


def peaks_from_strings(mzs: str, intensities: str) -> np.ndarray:
    m = np.array([float(x) for x in mzs.split(",")], dtype=np.float32)
    i = np.array([float(x) for x in intensities.split(",")],
                 dtype=np.float32)
    return np.column_stack([m, i])


# --------------------------------------------------------------------------
# --------------------------------------------------------------------------
def _p_to_str(p):
    if p is None or not np.isfinite(p):
        return "n/a"
    if p < 1e-300:
        return "< 1e-300"
    return f"{p:.2e}"


def _stars(p_adj, delta):
    if p_adj is None or not np.isfinite(p_adj) or not np.isfinite(delta):
        return "n/a"
    if abs(delta) < MIN_EFFECT:
        return "ns"
    if p_adj < 1e-4:
        return "****"
    if p_adj < 1e-3:
        return "***"
    if p_adj < 1e-2:
        return "**"
    if p_adj < 0.05:
        return "*"
    return "ns"


def _bootstrap_delta_ci(x, y, rng, n_boot):
    n, m = len(x), len(y)
    ds = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        xb = rng.choice(x, n, replace=True)
        yb = rng.choice(y, m, replace=True)
        ub = float(mannwhitneyu(xb, yb, alternative="two-sided").statistic)
        ds[b] = 2.0 * ub / (n * m) - 1.0
    return np.percentile(ds, [2.5, 97.5])


def pairwise_stats(groups, n_boot=BOOTSTRAP_REPS, seed=42):
    nonempty = [g for g in groups if len(g) > 0]
    kw_p = np.nan
    kw_eps2 = np.nan
    if len(nonempty) >= 2 and all(len(g) > 1 for g in nonempty):
        try:
            res = kruskal(*nonempty)
            kw_p = float(res.pvalue)
            n_tot = sum(len(g) for g in nonempty)
            k = len(nonempty)
            if n_tot > k:
                kw_eps2 = (float(res.statistic) - k + 1.0) / (n_tot - k)
        except Exception:
            pass

    pairs = [(i, j) for i in range(len(groups))
             for j in range(i + 1, len(groups))]
    m = len(pairs)
    bm_stat = np.full(m, np.nan)
    raw_p = np.full(m, np.nan)
    deltas = np.full(m, np.nan)
    ci_low = np.full(m, np.nan)
    ci_high = np.full(m, np.nan)
    rng = np.random.default_rng(seed)

    for k, (i, j) in enumerate(pairs):
        x, y = groups[i], groups[j]
        if len(x) < 2 or len(y) < 2:
            continue
        try:
            bm = brunnermunzel(x, y, alternative="two-sided",
                               distribution="t")
            bm_stat[k] = float(bm.statistic)
            raw_p[k] = float(bm.pvalue)
        except Exception:
            continue
        u = float(mannwhitneyu(x, y, alternative="two-sided").statistic)
        delta = 2.0 * u / (len(x) * len(y)) - 1.0
        deltas[k] = delta
        try:
            lo, hi = _bootstrap_delta_ci(x, y, rng, n_boot)
            ci_low[k], ci_high[k] = float(lo), float(hi)
        except Exception:
            pass

    bonf_p = np.minimum(1.0, raw_p * m)
    significant = (bonf_p < 0.05) & (np.abs(deltas) >= MIN_EFFECT)
    return (kw_p, kw_eps2, pairs, bm_stat, raw_p, bonf_p, deltas,
            ci_low, ci_high, significant)


def _assign_bracket_levels(pairs):
    levels = {}
    occupied = []
    for (i, j) in sorted(pairs, key=lambda p: (p[1] - p[0], p[0])):
        level = 0
        while any(level == lv and not (j < s or i > e)
                  for (s, e, lv) in occupied):
            level += 1
        occupied.append((i, j, level))
        levels[(i, j)] = level
    return levels


def _draw_brackets(ax, pairs, pvals, deltas, levels, y_base,
                   step=0.17, tick=0.035):
    for (i, j), p, d in zip(pairs, pvals, deltas):
        if not np.isfinite(p):
            continue
        y = y_base + 0.04 + levels[(i, j)] * step
        x1, x2 = i + 1, j + 1
        ax.plot([x1, x1, x2, x2], [y - tick, y, y, y - tick],
                color="black", lw=0.6, clip_on=False)
        ax.text((x1 + x2) / 2.0, y + 0.01, _stars(p, d),
                ha="center", va="bottom", fontsize=6.0,
                fontweight="bold", clip_on=False)


def draw_panel_a(ax, groups):
    labels = [f"{lab}\nn={len(g):,}"
              for lab, g in zip(GROUP_LABELS, groups)]
    positions = np.arange(1, len(groups) + 1)
    logdata = [np.log10(1.0 + np.clip(g, 0, None)) for g in groups]
    nonempty_pos = [p for p, g in zip(positions, groups) if len(g) > 0]

    parts = ax.violinplot(
        [d for d, g in zip(logdata, groups) if len(g) > 0],
        positions=nonempty_pos, widths=0.78,
        showmeans=False, showmedians=True, showextrema=False,
        points=200, bw_method=0.3,
    )
    for body, color in zip(parts["bodies"],
                           [c for c, g in zip(GROUP_COLORS, groups)
                            if len(g) > 0]):
        body.set_facecolor(color)
        body.set_edgecolor("#333333")
        body.set_linewidth(0.5)
        body.set_alpha(0.72)
    parts["cmedians"].set_color("black")
    parts["cmedians"].set_linewidth(0.9)
    for pos, d in zip(nonempty_pos,
                      [d for d, g in zip(logdata, groups) if len(g) > 0]):
        ax.plot([pos], [np.median(d)], marker="o", markersize=2.6,
                markerfacecolor="white", markeredgecolor="black",
                markeredgewidth=0.5, zorder=5)

    (kw_p, kw_eps2, pairs, bm_stat, raw_p, bonf_p, deltas,
     ci_low, ci_high, significant) = pairwise_stats(groups)

    key_pairs = [(i, j) for (i, j) in pairs if i == 0]
    key_p = [p for (i, j), p in zip(pairs, bonf_p) if i == 0]
    key_d = [d for (i, j), d in zip(pairs, deltas) if i == 0]
    levels = _assign_bracket_levels(key_pairs)

    finite_log = [d for d in logdata if len(d) > 0]
    data_top = max(float(np.max(d)) for d in finite_log) if finite_log else 1.0
    y_base = data_top + 0.03
    top = y_base + 0.04 + (max(levels.values()) + 1) * 0.17 + 0.07
    _draw_brackets(ax, key_pairs, key_p, key_d, levels, y_base)

    ax.set_xlim(0.4, len(groups) + 0.6)
    ax.set_ylim(-0.05, top)
    ax.set_xticks(positions)
    ax.set_xticklabels(labels, fontsize=6.0, linespacing=1.05)
    kw_str = _p_to_str(kw_p)
    kw_txt = f"P {kw_str}" if kw_str.startswith("<") else f"P = {kw_str}"
    eps_txt = f"; \u03b5\u00b2 = {kw_eps2:.2f}" if np.isfinite(kw_eps2) else ""
    ax.set_ylabel("log$_{10}$(1 + SNR)", fontsize=7.4,
                  fontweight="bold")
    ax.grid(axis="y", color="#e6e6e6", linewidth=0.5, zorder=0)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


# --------------------------------------------------------------------------
# --------------------------------------------------------------------------
def draw_panel_b(ax, ax_cb, removed_df: pd.DataFrame):
    sub = removed_df.dropna(subset=["entropy_dist", "entropy_snr",
                                    "top1_vs_truth_similarity"]).copy()

    if len(sub) < 20:
        ax.axis("off")
        ax_cb.axis("off")
        return

    score_q = pd.qcut(sub["entropy_dist"], N_Q, labels=False,
                      duplicates="drop")
    snr_q = pd.qcut(sub["entropy_snr"], N_Q, labels=False,
                    duplicates="drop")
    score_bins = sorted(pd.Series(score_q).dropna().unique())
    snr_bins = sorted(pd.Series(snr_q).dropna().unique())
    n_s, n_n = len(score_bins), len(snr_bins)

    heatmap = np.full((n_n, n_s), np.nan)
    counts = np.zeros((n_n, n_s), dtype=int)
    for si, sb in enumerate(score_bins):
        for ni, nb in enumerate(snr_bins):
            mask = (score_q == sb) & (snr_q == nb)
            n = int(mask.sum())
            counts[ni, si] = n
            if n:
                heatmap[ni, si] = float(
                    sub.loc[mask, "top1_vs_truth_similarity"].mean())

    shown = heatmap.copy()
    shown[counts < MIN_CELL_N] = np.nan
    im = ax.imshow(
        np.ma.masked_invalid(shown),
        origin="lower", aspect="auto",
        extent=(0.5, n_s + 0.5, 0.5, n_n + 0.5),
        cmap="RdBu", vmin=0, vmax=HEAT_VMAX, interpolation="nearest",
    )
    for si in range(n_s):
        for ni in range(n_n):
            val = shown[ni, si]
            if np.isnan(val):
                continue
            ax.text(si + 1, ni + 1, f"{val:.2f}", ha="center", va="center",
                    fontsize=5.8, fontweight="bold", family="Arial",
                    color="white" if (val < 0.15 or val > 0.65) else "black")

    xs = np.arange(1, n_s + 1)
    ys = np.arange(1, n_n + 1)
    ax.set_xlim(0.5, n_s + 0.5)
    ax.set_ylim(0.5, n_n + 0.5)
    ax.set_xticks(xs)
    ax.set_yticks(ys)
    ax.set_xticklabels([f"Q{i}" for i in xs], fontsize=6.2)
    ax.set_yticklabels([f"Q{i}" for i in ys], fontsize=6.2)
    ax.set_xlabel("Entropy Score Quantile", fontsize=7.2,
                  fontweight="bold")
    ax.set_ylabel("SNR Quantile", fontsize=7.2, fontweight="bold")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    cbar = plt.colorbar(im, cax=ax_cb)
    cbar.set_label("Mean Tanimoto (top-1 vs truth)", fontsize=6.8,
                   fontweight="bold")
    cbar.ax.tick_params(labelsize=6)


# --------------------------------------------------------------------------
# --------------------------------------------------------------------------
def draw_panel_c(ax, truth: pd.DataFrame, scen: pd.DataFrame,
                 n_arrows: int, seed: int):
    """Score-?3NR shift for truth-in - correct queries ->truth removed.

    Only queries whose correct compound was ranked first in the truth-in
    benchmark are used; the matching truth_removed point of the same query
    is the "after" state. Nature-style colours: vermillion for before,
    blue for after.
    """
    t = truth.loc[truth["entropy_rank"] == 1,
                  ["compound_identifier", "entropy_dist", "entropy_snr",
                   "entropy_rank"]].copy()
    r = scen.loc[scen["scenario"] == "truth_removed",
                 ["compound_identifier", "entropy_dist", "entropy_snr"]].copy()
    m = t.merge(r, on="compound_identifier", suffixes=("_before", "_after"))
    for c in ("entropy_dist_before", "entropy_snr_before",
              "entropy_dist_after", "entropy_snr_after"):
        m[c] = pd.to_numeric(m[c], errors="coerce")
    m = m.dropna(subset=["entropy_dist_before", "entropy_snr_before",
                         "entropy_dist_after", "entropy_snr_after"])

    # log10(1+SNR) for display
    m["logsnr_before"] = np.log10(1.0 + np.clip(m["entropy_snr_before"],
                                                0, None))
    m["logsnr_after"] = np.log10(1.0 + np.clip(m["entropy_snr_after"],
                                               0, None))

    # Unified palette: truth-in correct = red; truth removed = blue.
    C_BEFORE = C_RED_DARK
    C_AFTER = C_BLUE_DARK

    # Scatter: after behind, before on top; larger, semi-transparent markers.
    ax.scatter(m["entropy_dist_after"], m["logsnr_after"],
               s=9, c=C_AFTER, alpha=0.25, linewidths=0, zorder=1)
    ax.scatter(m["entropy_dist_before"], m["logsnr_before"],
               s=9, c=C_BEFORE, alpha=0.28, linewidths=0, zorder=2)

    # sampled arrows: before (truth in, correct) -> after (truth removed)
    rng = np.random.default_rng(seed)
    n_arrows = min(n_arrows, len(m))
    idx = rng.choice(len(m), n_arrows, replace=False)
    arrows = m.iloc[idx].copy()
    for _, row in arrows.iterrows():
        ax.annotate(
            "", xy=(row["entropy_dist_after"], row["logsnr_after"]),
            xytext=(row["entropy_dist_before"], row["logsnr_before"]),
            arrowprops=dict(arrowstyle="-|>", color="#4D4D4D",
                            lw=0.4, alpha=0.40, shrinkA=0, shrinkB=0,
                            mutation_scale=4.5),
            zorder=3,
        )

    ax.set_xlim(0, 1.0)
    ymax = max(m["logsnr_before"].max(), m["logsnr_after"].max(),
               1e-3) * 1.05
    ax.set_ylim(0, ymax)
    ax.set_xlabel("Top-1 entropy score", fontsize=7.4, fontweight="bold")
    ax.set_ylabel("log$_{10}$(1 + SNR)", fontsize=7.4,
                  fontweight="bold")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(direction="out", length=3, width=0.6)

    handles = [
        Line2D([], [], marker="o", ls="", markersize=3.5,
               markerfacecolor=C_BEFORE, markeredgecolor="none",
               label=f"Truth in \u00b7 correct (before, n={len(m):,})"),
        Line2D([], [], marker="o", ls="", markersize=3.5,
               markerfacecolor=C_AFTER, markeredgecolor="none",
               label=f"Truth removed (after, n={len(m):,})"),
        Line2D([], [], color="#4D4D4D", lw=0.8, marker=">",
               markersize=3,
               label=f"Before \u2192 After ({n_arrows} sampled)"),
    ]
    ax.legend(handles=handles, loc="upper right", fontsize=6.0,
              frameon=False, borderpad=0.2, handletextpad=0.4,
              labelspacing=0.35)

    # summary for the console
    d_score = (m["entropy_dist_after"] - m["entropy_dist_before"])
    d_logsnr = (m["logsnr_after"] - m["logsnr_before"])
    print(f"  Panel c (truth-in correct only): {len(m):,} paired queries; "
          f"median Deltascore={d_score.median():+.3f}, "
          f"median Deltalog10(1+SNR)={d_logsnr.median():+.3f}; "
          f"{n_arrows} arrows")


# ---------------------------------------------------------------------------
# 6. Panel d - structural similarity density of matched query-candidate pairs
# ---------------------------------------------------------------------------

_D_LIB = None
_D_PEAK_CACHE = {}
_D_FP_SUM_CACHE = {}


def _panel_d_init(cache_dir):
    global _D_LIB, _D_PEAK_CACHE, _D_FP_SUM_CACHE
    _D_LIB = Library(cache_dir)
    _D_PEAK_CACHE = {}
    _D_FP_SUM_CACHE = {}


def _panel_d_peaks(i):
    peaks = _D_PEAK_CACHE.get(i)
    if peaks is None:
        peaks = clean_spectrum(_D_LIB.peaks(i))
        _D_PEAK_CACHE[i] = peaks
    return peaks


def _panel_d_process(task):
    (label, qid, adduct, pmz, q_smiles, mzs, intensities,
     score, snr) = task
    if _D_LIB is None:
        return []

    qraw = peaks_from_strings(mzs, intensities)
    qclean = clean_spectrum(qraw)
    if len(qclean) == 0:
        return []
    try:
        qfp = smiles_to_fp(q_smiles, fp_type="morgan", radius=2,
                           n_bits=2048)
    except Exception:
        return []
    if qfp is None:
        return []
    qsum = int(np.count_nonzero(qfp))

    cand = _D_LIB.candidates(adduct, pmz, TOL)
    scored = []
    for i in cand:
        peaks = _panel_d_peaks(i)
        if len(peaks) == 0:
            continue
        n_matched = len(match_peaks_in_spectra(qclean, peaks,
                                               ms2_da=0.02))
        if n_matched < PANEL_D_MIN_MATCHED:
            continue
        try:
            s = float(entropy_similarity(
                qclean, peaks, method="entropy", ms2_da=0.02,
                need_clean_spectra=False, need_normalize_result=True))
        except Exception:
            continue
        fpc = _D_LIB.fp(i)
        if fpc is None:
            continue
        csum = _D_FP_SUM_CACHE.get(i)
        if csum is None:
            csum = int(np.count_nonzero(fpc))
            _D_FP_SUM_CACHE[i] = csum
        inter = int(np.count_nonzero(np.bitwise_and(qfp, fpc)))
        union = qsum + csum - inter
        sim = inter / union if union > 0 else 0.0
        scored.append((s, i, n_matched, sim))

    if not scored:
        return []
    scored.sort(key=lambda t: t[0], reverse=True)

    rows = []
    for rank, (s, i, n_matched, sim) in enumerate(
            scored[:PANEL_D_TOP_N], start=1):
        rows.append({
            "snr_group": label,
            "compound_identifier": qid,
            "entropy_score": float(score),
            "entropy_snr": float(snr),
            "rank": rank,
            "candidate_score": round(float(s), 6),
            "n_matched_peaks": int(n_matched),
            "structural_similarity": round(float(sim), 6),
            "candidate_smiles": _D_LIB.smiles[i],
        })
    return rows


def collect_panel_d_pairs(truth, qmap, workers):
    df = truth.dropna(subset=["entropy_dist", "entropy_snr"]).copy()
    df["score_q"] = pd.qcut(df["entropy_dist"], N_Q, labels=False,
                            duplicates="drop")
    q10 = df[df["score_q"] == df["score_q"].max()].copy()
    if q10.empty:
        return pd.DataFrame(), []
    q10["snr_q"] = pd.qcut(q10["entropy_snr"], N_Q, labels=False,
                           duplicates="drop")
    snr_bins = sorted(q10["snr_q"].dropna().unique().tolist())
    if len(snr_bins) < 5:
        return pd.DataFrame(), []

    group_defs = [
        ("SNR Q10", snr_bins[-1], C_BLUE_DARK),
        ("SNR Q5", snr_bins[4], C_GRAY),
        ("SNR Q1", snr_bins[0], C_RED_DARK),
    ]

    tasks = []
    for label, snr_bin, _color in group_defs:
        sub = q10[q10["snr_q"] == snr_bin]
        for _, r in sub.iterrows():
            qid = r["compound_identifier"]
            q = qmap.get(qid)
            if q is None:
                continue
            tasks.append((
                label, qid, str(r["adduct"]).strip(),
                float(r["precursor_mz"]), str(r["smiles"]),
                q["mzs"], q["intensities"],
                float(r["entropy_dist"]), float(r["entropy_snr"]),
            ))
    if not tasks:
        return pd.DataFrame(), group_defs

    print(f"  Panel d: {len(tasks):,} Q10-score queries "
          f"({workers} workers)...")
    all_rows = []
    if workers <= 1:
        _panel_d_init(CACHE_DIR)
        iterator = tasks
        pool = None
    else:
        pool = mp.get_context("spawn").Pool(
            processes=workers, initializer=_panel_d_init,
            initargs=(CACHE_DIR,))
        iterator = pool.imap_unordered(_panel_d_process, tasks,
                                       chunksize=1)

    pbar = tqdm(total=len(tasks), desc="  Panel d queries",
                unit="query", ncols=100)
    for rows in iterator:
        if rows:
            all_rows.extend(rows)
        pbar.update(1)
    pbar.close()
    if pool is not None:
        pool.close()
        pool.join()

    return pd.DataFrame(all_rows), group_defs


def draw_panel_d_density(ax, pairs_df, group_defs):
    """Density of query-vs-candidate structural similarity.

    For each Q10-score query, only the top-20 candidates by entropy score
    (>= 3 matched peaks) are kept; x = exact Morgan Tanimoto similarity
    between the query's true structure and the candidate; y = normalized
    KDE density; one curve per SNR decile group (Q10 / Q5 / Q1).
    """
    if pairs_df.empty:
        ax.axis("off")
        return

    x = np.linspace(0.0, 1.0, 256)
    for label, _snr_bin, color in group_defs:
        sub = pairs_df[pairs_df["snr_group"] == label]
        arr = sub["structural_similarity"].to_numpy(dtype=float)
        if len(arr) < 2:
            continue
        try:
            y = gaussian_kde(arr, bw_method=0.1)(x)
        except Exception:
            hist, edges = np.histogram(arr, bins=50, range=(0, 1),
                                       density=True)
            y = np.interp(x, 0.5 * (edges[:-1] + edges[1:]), hist)
        y = np.clip(y, 0.0, None)
        area = float(np.trapezoid(y, x))
        if area > 0:
            y = y / area
        n_queries = sub["compound_identifier"].nunique()
        ax.plot(x, y, color=color, linewidth=1.4,
                label=f"{label}  (queries={n_queries:,}, "
                      f"pairs={len(arr):,})")
        ax.fill_between(x, 0.0, y, color=color, alpha=0.15)
        print(f"  Panel d {label}: {n_queries:,} queries, "
              f"{len(arr):,} pairs, mean={arr.mean():.3f}, "
              f"median={np.median(arr):.3f}")

    ax.set_xlim(0, 1)
    ax.set_xlabel("Structural similarity (Tanimoto)", fontsize=7.4,
                  fontweight="bold")
    ax.set_ylabel("Normalized density", fontsize=7.4,
                  fontweight="bold")
    ax.tick_params(labelsize=6.0, direction="out", length=2.5, width=0.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper left", fontsize=5.8, frameon=False,
              handletextpad=0.4, labelspacing=0.35)


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Standalone Revision Figure 1 (5 Da), panels a-d."
    )
    parser.add_argument("--arrows", type=int, default=100,
                        help="Number of before-after arrows in panel c.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=PANEL_D_WORKERS,
                        help=f"Panel d workers (default: {PANEL_D_WORKERS}).")
    args = parser.parse_args(argv)

    print("=" * 74)
    print("  Revision Figure 1 (5 Da) - panels a-d")
    print("=" * 74)

    truth, scen = load_data()
    removed_df = scen[scen["scenario"] == "truth_removed"].copy()
    groups = build_groups(truth, scen)
    for lab, g in zip(GROUP_LABELS, groups):
        print(f"  {lab.replace(chr(10), ' '):<24s} n={len(g):7,d}  "
              f"median SNR={np.median(g) if len(g) else float('nan'):9.2f}")

    print("\nLoading query spectra for panel d...")
    qmap = load_query_map()
    print(f"  Query records: {len(qmap):,}")

    fig = plt.figure(figsize=(12.6, 10.2), facecolor="white")
    gs = GridSpec(
        2, 2, figure=fig,
        left=0.07, right=0.975, bottom=0.07, top=0.94,
        wspace=0.26, hspace=0.38,
        width_ratios=[1.0, 1.0], height_ratios=[1.0, 1.0],
    )

    # panel a
    ax_a = fig.add_subplot(gs[0, 0])
    draw_panel_a(ax_a, groups)
    add_panel_label(ax_a, "a", x=-0.12, y=1.07)

    # panel b (heatmap + dedicated colorbar)
    gs_b = gs[0, 1].subgridspec(1, 2, width_ratios=[1.0, 0.04],
                                wspace=0.06)
    ax_b = fig.add_subplot(gs_b[0, 0])
    ax_bcb = fig.add_subplot(gs_b[0, 1])
    draw_panel_b(ax_b, ax_bcb, removed_df)
    add_panel_label(ax_b, "b", x=-0.14, y=1.07)

    # panel c
    ax_c = fig.add_subplot(gs[1, 0])
    draw_panel_c(ax_c, truth, scen, args.arrows, args.seed)
    add_panel_label(ax_c, "c", x=-0.12, y=1.07)

    # panel d - top-20 candidate structural similarity density
    ax_d = fig.add_subplot(gs[1, 1])
    pairs_df, group_defs = collect_panel_d_pairs(
        truth, qmap, args.workers)
    draw_panel_d_density(ax_d, pairs_df, group_defs)
    add_panel_label(ax_d, "d", x=-0.12, y=1.06)

    def _save(fig, path, fmt):
        try:
            fig.savefig(path, format=fmt)
            print(f"Saving  ->{path}")
        except PermissionError:
            alt = path.replace(f".{fmt}", f"_new.{fmt}")
            fig.savefig(alt, format=fmt)
            print(f"WARNING: {path} is locked (open in a viewer?); "
                  f"saved ->{alt}")

    _save(fig, OUT_PNG, "png")
    _save(fig, OUT_PDF, "pdf")
    print(f"Done -{os.path.basename(OUT_PNG)} / {os.path.basename(OUT_PDF)}")
    print("=" * 74)


if __name__ == "__main__":
    main()
