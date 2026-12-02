#!/usr/bin/env python3
"""plot_revision_figure_5.py
===========================
Revision Figure 5: SNR-based vs Passatutto filtering for MassSpecGym.

For 5 Da and 10 ppm (entropy and cosine), five criteria are compared:
  All | SNR p<0.05 | SNR p<0.01 | Passatutto p<0.05 | Passatutto p<0.01

  bars  : top-1 accuracy among retained queries (left axis)
  line  : number of retained queries (right axis)
  dashed: total number of queries in that window

Style follows plot_revision_figure_1.py (RdBu red/blue/gray palette,
Arial 7 pt, no top/right spines, lowercase panel letters, 600 dpi).

Input data (existing under this repository; only the files that were not
already present here were copied into revision/):
  revision/benchmark_5Da_pval.csv          (SNR permutation p, 5 Da)
  revision/benchmark_10ppm_pval.csv        (SNR permutation p, 10 ppm)
  revision/benchmark_5Da_em.csv            (Passatutto EM p, 5 Da)
  revision/benchmark_10ppm_em.csv          (Passatutto EM p, 10 ppm, pre-existing)
  analysis/MassSpecGym_Matching/...        (fallback location)

Outputs:
  plot_revision_figure_5.png / .pdf / .csv
"""

from __future__ import annotations

import argparse
import csv
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.dirname(SCRIPT_DIR)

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

# RdBu palette shared with revision Figure 1
C_RED_DARK = "#B2182B"
C_RED_LIGHT = "#F4A582"
C_BLUE_DARK = "#2166AC"
C_GRAY = "#7F7F7F"
C_BLUE_LIGHT = "#92C5DE"

WINDOWS = ["5Da", "10ppm"]
METHODS = ["entropy", "cosine"]
CATS = ["All", "SNR\np<0.05", "SNR\np<0.01", "Passatutto\np<0.05",
        "Passatutto\np<0.01"]
CAT_SHORT = ["All", "SNR p<0.05", "SNR p<0.01", "Passatutto p<0.05",
             "Passatutto p<0.01"]
CAT_COLORS = [C_GRAY, C_BLUE_LIGHT, C_BLUE_DARK, C_RED_LIGHT, C_RED_DARK]
THRESHOLDS = [None, ("snr", 0.05), ("snr", 0.01), ("em", 0.05), ("em", 0.01)]


def resolve_input(name: str) -> str:
    """Find a result CSV in revision/ or analysis/MassSpecGym_Matching/."""
    candidates = [
        os.path.join(SCRIPT_DIR, name),
        os.path.join(BASE_DIR, "analysis", "MassSpecGym_Matching", name),
    ]
    for path in candidates:
        if os.path.isfile(path):
            return path
    raise SystemExit("missing input: %s (looked in %s)"
                     % (name, " ; ".join(candidates)))


def load(path):
    with open(path, newline="", encoding="utf-8") as f:
        return {r["compound_identifier"]: r for r in csv.DictReader(f)}


def as_float(s):
    try:
        v = float(s)
    except (TypeError, ValueError):
        return None
    return v if v == v else None


def as_int(s):
    try:
        return int(float(s))
    except (TypeError, ValueError):
        return None


def metrics(rows, method, source=None, thr=None):
    """(retained count, top-1 accuracy %) for one criterion."""
    kind = None
    if source == "snr":
        kind = "%s_p_value" % method
    elif source == "em":
        kind = "%s_em_pvalue" % method
    ranks = []
    for r in rows.values():
        rk = as_int(r.get("%s_rank" % method, ""))
        if rk is None:
            continue
        if kind is not None:
            p = as_float(r.get(kind, ""))
            if p is None or not (p < thr):
                continue
        ranks.append(rk)
    if not ranks:
        return 0, float("nan")
    return len(ranks), 100.0 * sum(1 for x in ranks if x == 1) / len(ranks)


def add_panel_label(ax, label, x=-0.16, y=1.05):
    ax.text(x, y, label, transform=ax.transAxes, fontsize=10,
            fontweight="bold", ha="left", va="top", clip_on=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=SCRIPT_DIR)
    args = ap.parse_args()
    out_dir = args.out_dir
    os.makedirs(out_dir, exist_ok=True)

    data = {}
    for w in WINDOWS:
        data[(w, "snr")] = load(resolve_input("benchmark_%s_pval.csv" % w))
        data[(w, "em")] = load(resolve_input("benchmark_%s_em.csv" % w))

    rows_csv = []
    fig, axes = plt.subplots(2, 2, figsize=(9.6, 8.2), facecolor="white")
    letters = ["a", "b", "c", "d"]
    for i, w in enumerate(WINDOWS):
        n_total = len(data[(w, "snr")])
        for j, m in enumerate(METHODS):
            ax = axes[i, j]
            accs, counts = [], []
            for cat, spec in zip(CATS, THRESHOLDS):
                if spec is None:
                    n, a = metrics(data[(w, "snr")], m)
                else:
                    n, a = metrics(data[(w, spec[0])], m, spec[0], spec[1])
                counts.append(n)
                accs.append(a)
                rows_csv.append([w, m, cat.replace("\n", " "), n,
                                 round(100.0 * n / n_total, 2), round(a, 2)])

            x = np.arange(len(CATS))

            # bars: top-1 accuracy
            ax.bar(x, accs, width=0.66, color=CAT_COLORS, edgecolor="black",
                   linewidth=0.5, zorder=2)
            for xi, a in zip(x, accs):
                ax.text(xi, a + 0.8, "%.1f" % a, ha="center", va="bottom",
                        fontsize=5.9, color="black", zorder=5)
            ax.set_ylim(60, 100)
            ax.set_ylabel("Top-1 accuracy (%)", fontsize=7.4)
            ax.set_xticks(x)
            ax.set_xticklabels(CATS, fontsize=6.0, linespacing=1.05)
            ax.grid(axis="y", color="#e6e6e6", linewidth=0.5, zorder=0)
            ax.spines["top"].set_visible(False)
            ax.tick_params(direction="out", length=3, width=0.6)

            # line: retained queries (right axis)
            ax2 = ax.twinx()
            ax2.plot(x, counts, color="black", marker="o", markersize=3.4,
                     linewidth=1.0, zorder=4)
            ax2.axhline(n_total, color=C_GRAY, linestyle=(0, (4, 2)),
                        linewidth=0.9, zorder=1)
            ax2.set_ylim(0, n_total * 1.12)
            ax2.set_ylabel("Retained queries", fontsize=7.4, labelpad=2)
            ax2.tick_params(direction="out", length=3, width=0.6, labelsize=6.5)
            ax2.spines["top"].set_visible(False)

            add_panel_label(ax, letters[i * 2 + j])
            ax.set_title("%s — %s  (n=%d)"
                         % ("5 Da" if w == "5Da" else "10 ppm", m, n_total),
                         fontsize=8.0, pad=3)

    cat_handles = [Patch(facecolor=c, edgecolor="black", linewidth=0.4, label=l)
                   for c, l in zip(CAT_COLORS, CAT_SHORT)]
    line_handles = [
        Line2D([0], [0], color="black", marker="o", markersize=3.4,
               linewidth=1.0, label="Retained queries (right axis)"),
        Line2D([0], [0], color=C_GRAY, linestyle=(0, (4, 2)),
               linewidth=0.9, label="Total queries (dashed)"),
    ]
    fig.legend(handles=cat_handles, loc="lower center", ncol=5,
               bbox_to_anchor=(0.5, 0.028), frameon=False, fontsize=6.4,
               handlelength=1.4, columnspacing=1.2)
    fig.legend(handles=line_handles, loc="lower center", ncol=2,
               bbox_to_anchor=(0.5, -0.002), frameon=False, fontsize=6.4,
               handlelength=1.8, columnspacing=1.8)

    fig.tight_layout(rect=[0, 0.06, 1, 1], w_pad=2.2)
    fig.subplots_adjust(wspace=0.36)

    png = os.path.join(out_dir, "plot_revision_figure_5.png")
    pdf = os.path.join(out_dir, "plot_revision_figure_5.pdf")
    fig.savefig(png, dpi=600, facecolor="white")
    fig.savefig(pdf, facecolor="white")
    print("figure:", png)
    print("pdf   :", pdf)

    csv_path = os.path.join(out_dir, "plot_revision_figure_5.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["window", "method", "criterion", "n_kept", "pct_kept",
                         "acc1"])
        writer.writerows(rows_csv)
    print("table :", csv_path)
    for row in rows_csv:
        print("  %-5s %-7s %-18s kept %5d (%5.1f%%) acc@1 %6.2f"
              % tuple(row))


if __name__ == "__main__":
    main()
