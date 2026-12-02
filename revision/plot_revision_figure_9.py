#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""plot_revision_figure_9.py
===========================
Revision Figure 9: top-1 entropy distribution by SNR p-value tier.

Panel a = Serum (xueqing), panel b = Patchouli extract (Guanghuoxiang).
Features (= de-duplicated query spectra) are split by the permutation
p-value (top-1 removed + shuffled null, B = 100, computed on the uncapped
raw S³NR) of the SNR.

  left  : binned feature counts of the top-1 entropy similarity for
          All / p<0.1 / p<0.05 / p<0.01 (nested), with a broken y-axis so
          the large low-entropy spike of the "All" tier does not compress
          the filtered curves
  right : total number of features in each tier

Style follows plot_revision_figure_1.py (RdBu palette, Arial 7 pt, no
top/right spines, lowercase panel letters, 600 dpi).

Input data (revision/, derived from the xueqing MS2 library search; only the
columns needed for this figure were exported):
  revision/xueqing_top1_score_pvalue.csv
  revision/guanghuoxiang_top1_score_pvalue.csv
  revision/*_top1_score_pvalue_gamma1.csv   (gamma = 1 variant; use
      --data-suffix _gamma1 --out-stem plot_revision_figure_9_gamma1)
  Use --no-break a (or xueqing) to draw panel a on a single, untruncated
  y-axis; panel b keeps the broken axis.
Fallback (full pipeline output, if present):
  analysis/xueqing_MS2_NIST23_matching/snr/min3_candidates/
      {dataset}_top1removed_per_query.csv

Outputs:
  plot_revision_figure_9.png / .pdf
"""

import argparse
import csv
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.dirname(SCRIPT_DIR)
FALLBACK_DIR = os.path.join(BASE_DIR, "analysis", "xueqing_MS2_NIST23_matching",
                            "snr", "min3_candidates")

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
C_RED_PALE = "#FDDBC7"
C_GRAY = "#7F7F7F"

DATASETS = [("xueqing", "a", "Serum"),
            ("guanghuoxiang", "b", "Patchouli extract")]
NBINS = 40


def resolve_input(dataset, suffix=""):
    """Find the per-query score/p-value CSV for one dataset."""
    candidates = [
        os.path.join(SCRIPT_DIR,
                     "%s_top1_score_pvalue%s.csv" % (dataset, suffix)),
        os.path.join(FALLBACK_DIR,
                     "%s_top1removed_per_query.csv" % dataset),
    ]
    for path in candidates:
        if os.path.isfile(path):
            return path
    raise SystemExit("missing input for %s (looked in %s)"
                     % (dataset, " ; ".join(candidates)))


def load_rows(dataset, suffix=""):
    path = resolve_input(dataset, suffix)
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    ent, p = [], []
    for r in rows:
        try:
            e = float(r["top1_score"])
            pv = float(r["p_value"])
        except (KeyError, TypeError, ValueError):
            continue
        if np.isfinite(e) and np.isfinite(pv):
            ent.append(e)
            p.append(pv)
    return np.asarray(ent), np.asarray(p)


def break_limits(all_counts, centers):
    """Lower-axis top and upper-axis bottom for the broken y-axis."""
    peak = float(all_counts.max())
    bulk = float(all_counts[centers >= 0.075].max()) if np.any(centers >= 0.075) else peak
    if peak <= bulk * 1.6:                     # no meaningful spike: no break
        return None, None
    y_low = bulk * 1.25
    y_high = max(bulk * 1.8, peak * 0.5)
    if y_high >= peak * 0.85:
        return None, None
    return y_low, y_high


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=SCRIPT_DIR)
    ap.add_argument("--data-suffix", default="")
    ap.add_argument("--out-stem", default="plot_revision_figure_9")
    ap.add_argument("--no-break", default="",
                    help="comma-separated panels to draw without a broken "
                         "y-axis, e.g. 'a' or 'xueqing'")
    args = ap.parse_args()
    no_break = {x.strip() for x in args.no_break.split(",") if x.strip()}
    out_dir = args.out_dir
    os.makedirs(out_dir, exist_ok=True)

    fig = plt.figure(figsize=(7.0, 5.8), facecolor="white")
    outer = GridSpec(2, 2, width_ratios=[4.0, 1.65], height_ratios=[1, 1],
                     wspace=0.20, hspace=0.42,
                     left=0.09, right=0.94, top=0.93, bottom=0.11)
    bins = np.linspace(0.0, 1.0, NBINS + 1)
    centers = 0.5 * (bins[:-1] + bins[1:])
    d = 0.012

    for row, (dataset, letter, title) in enumerate(DATASETS):
        ent, p = load_rows(dataset, args.data_suffix)
        groups = [
            ("All", np.ones_like(p, dtype=bool), C_GRAY, "All"),
            ("p < 0.1", p < 0.1, C_RED_PALE, "p<0.1"),
            ("p < 0.05", p < 0.05, C_RED_LIGHT, "p<0.05"),
            ("p < 0.01", p < 0.01, C_RED_DARK, "p<0.01"),
        ]
        curves = []
        counts_total, short, handles = [], [], []
        for label, mask, color, short_label in groups:
            vals = ent[mask]
            counts, _ = np.histogram(vals, bins=bins)
            curves.append((counts, color))
            counts_total.append(vals.size)
            short.append(short_label)
            handles.append(Line2D([0], [0], color=color, lw=1.4,
                                  label="%s  (n=%s)"
                                  % (label, format(vals.size, ","))))

        y_low, y_high = break_limits(curves[0][0], centers)
        disable_break = (letter in no_break) or (dataset in no_break)
        if disable_break:
            y_low = y_high = None

        if disable_break:
            # One full-height axis: the y-axis is not truncated.
            ax_top = None
            ax_bot = fig.add_subplot(outer[row, 0])
        else:
            sub = outer[row, 0].subgridspec(2, 1, height_ratios=[1.0, 2.6],
                                            hspace=0.08)
            ax_top = fig.add_subplot(sub[0])
            ax_bot = fig.add_subplot(sub[1], sharex=ax_top)
        axb = fig.add_subplot(outer[row, 1])

        for ax in ((ax_bot,) if ax_top is None else (ax_top, ax_bot)):
            for counts, color in curves:
                ax.step(centers, counts, where="mid", color=color, linewidth=1.4)
            ax.set_xlim(0, 1)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.tick_params(direction="out", length=3, width=0.6)

        if y_low is not None:
            ax_bot.set_ylim(0, y_low)
            ax_top.set_ylim(y_high, max(c[0].max() for c in curves) * 1.08)
            # hide the touching spines and draw the break marks
            ax_top.spines["bottom"].set_visible(False)
            ax_bot.spines["top"].set_visible(False)
            ax_top.tick_params(axis="x", which="both", bottom=False,
                               labelbottom=False)
            ax_top.plot((-d, +d), (-d, +d), transform=ax_top.transAxes,
                        color="black", lw=0.8, clip_on=False)
            ax_bot.plot((-d, +d), (1 - d, 1 + d), transform=ax_bot.transAxes,
                        color="black", lw=0.8, clip_on=False)
        else:
            if ax_top is not None:
                ax_top.set_visible(False)
            ax_bot.set_ylim(0, max(c[0].max() for c in curves) * 1.15)

        ax_bot.set_xlabel("Top-1 entropy similarity", fontsize=7.4)
        ax_bot.set_ylabel("Number of features", fontsize=7.4)
        label_ax = ax_top if ax_top is not None else ax_bot
        label_y = 1.10 if ax_top is not None else 1.05
        label_ax.legend(handles=handles, loc="upper right", frameon=False,
                        fontsize=6.4, handlelength=1.4)
        label_ax.text(-0.10, label_y, letter, transform=label_ax.transAxes,
                      fontsize=10, fontweight="bold", ha="left", va="baseline",
                      clip_on=False)
        label_ax.text(-0.062, label_y, title, transform=label_ax.transAxes,
                      fontsize=8.0, ha="left", va="baseline", clip_on=False)

        # right: total feature counts
        xpos = np.arange(len(groups))
        axb.bar(xpos, counts_total, width=0.62,
                color=[g[2] for g in groups], edgecolor="black", linewidth=0.5)
        for xi, c in zip(xpos, counts_total):
            axb.text(xi, c * 1.02, format(c, ","), ha="center", va="bottom",
                     fontsize=6.2)
        axb.set_xticks(xpos)
        axb.set_xticklabels(short, fontsize=6.2)
        axb.set_xlim(-0.6, len(groups) - 0.4)
        axb.set_ylim(0, max(counts_total) * 1.18)
        axb.tick_params(direction="out", length=3, width=0.6, labelsize=6.2)
        axb.yaxis.tick_right()
        axb.yaxis.set_label_position("right")
        axb.set_ylabel("Features", fontsize=7.0, labelpad=4)
        axb.spines["top"].set_visible(False)
        axb.spines["left"].set_visible(False)

        print("%-14s (%s) n=%s | all %s  p<0.1 %s  p<0.05 %s  p<0.01 %s"
              % (dataset, title, format(ent.size, ","),
                 format(counts_total[0], ","), format(counts_total[1], ","),
                 format(counts_total[2], ","), format(counts_total[3], ",")))

    png = os.path.join(out_dir, args.out_stem + ".png")
    pdf = os.path.join(out_dir, args.out_stem + ".pdf")
    fig.savefig(png, dpi=600, facecolor="white")
    fig.savefig(pdf, facecolor="white")
    print("figure:", png)
    print("pdf   :", pdf)


if __name__ == "__main__":
    main()
