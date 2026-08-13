"""
plot_supp_fig_3.py
===================
Supplementary Figure 3: Per-method Accuracy Stratified by SNR
(±10 Da precursor window, 6 non-entropy methods).

Each panel shows Accuracy vs Score Quantile for a single method,
split by SNR tertile (High / Mid / Low).

Layout: 2 rows × 3 columns
  a — cosine     b — euclidean    c — manhattan
  d — chebyshev  e — fidelity     f — jaccard

Data: scripts/output/MassSpecGym_Matching/benchmark_10Da.csv
"""

import os, sys, warnings
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

warnings.filterwarnings("ignore")

# ═══════════════════════════════════════════════════════════════════════════
# 0. Paths & configuration
# ═══════════════════════════════════════════════════════════════════════════

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.dirname(SCRIPT_DIR)
CSV_PATH = os.path.join(BASE_DIR, "analysis", "MassSpecGym_Matching",
                        "benchmark_10Da.csv")
OUTPUT_PDF = os.path.join(SCRIPT_DIR, "plot_supp_fig_3.pdf")
OUTPUT_PNG = os.path.join(SCRIPT_DIR, "plot_supp_fig_3.png")

# Methods to show (all except entropy)
METHODS = ["cosine", "euclidean", "manhattan", "chebyshev", "fidelity", "jaccard"]
METHOD_LABELS = {
    "cosine":    "Cosine",
    "euclidean": "Euclidean",
    "manhattan": "Manhattan",
    "chebyshev": "Chebyshev",
    "fidelity":  "Fidelity",
    "jaccard":   "Jaccard",
}

SNR_THRESHOLD = 10
SNR_TIER_COLORS = {"High SNR": "#d62728", "Mid SNR": "#7f7f7f", "Low SNR": "#1f77b4"}

# ═══════════════════════════════════════════════════════════════════════════
# 1. Global matplotlib style
# ═══════════════════════════════════════════════════════════════════════════

plt.rcParams.update({
    "font.family":        "sans-serif",
    "font.sans-serif":    ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size":          7,
    "axes.titlesize":     8.5,
    "axes.labelsize":     7.5,
    "xtick.labelsize":    6.5,
    "ytick.labelsize":    6.5,
    "legend.fontsize":    6,
    "figure.dpi":         300,
    "savefig.dpi":        300,
    "savefig.bbox":       "tight",
    "savefig.pad_inches": 0.05,
    "axes.linewidth":     0.8,
    "xtick.major.width":  0.6,
    "ytick.major.width":  0.6,
    "xtick.major.size":   3,
    "ytick.major.size":   3,
    "xtick.minor.width":  0.4,
    "ytick.minor.width":  0.4,
    "xtick.minor.size":   1.5,
    "ytick.minor.size":   1.5,
    "legend.frameon":     False,
})


def add_panel_label(ax, label, x=-0.08, y=1.02):
    ax.text(x, y, label, transform=ax.transAxes,
            fontsize=11, fontweight="bold", ha="left", va="top")


# ═══════════════════════════════════════════════════════════════════════════
# 2. Read & reshape data
# ═══════════════════════════════════════════════════════════════════════════

def read_and_reshape(csv_path):
    """Read CSV → long-format DataFrame (all methods)."""
    df = pd.read_csv(csv_path)

    dist_cols = [c for c in df.columns if c.endswith("_dist")]
    all_methods = sorted(set(c.replace("_dist", "") for c in dist_cols))
    print(f"  All methods detected: {all_methods}")

    records = []
    for m in all_methods:
        for _, row in df.iterrows():
            records.append({
                "method":       m,
                "match_score":  row[f"{m}_dist"],
                "rank":         row[f"{m}_rank"],
                "snr":          row[f"{m}_snr"],
                "correct":      int(row[f"{m}_rank"] == 1),
            })

    long_df = pd.DataFrame(records)

    # SNR tertile (fixed boundaries)
    long_df["snr_tertile"] = pd.cut(
        long_df["snr"], bins=[0, 5, 100, 1000],
        labels=["Low SNR", "Mid SNR", "High SNR"],
        include_lowest=True
    )

    # Per-method score quantile
    long_df["score_quantile"] = long_df.groupby("method")["match_score"].transform(
        lambda x: pd.qcut(x, 10, labels=False, duplicates="drop") + 1
    )

    return long_df


# ═══════════════════════════════════════════════════════════════════════════
# 3. Draw a single method panel
# ═══════════════════════════════════════════════════════════════════════════

def draw_method_panel(ax, long_df, method):
    """Accuracy across Score Quantiles × SNR tertiles for *method*."""

    sub = long_df[long_df["method"] == method].dropna(
        subset=["score_quantile", "correct", "snr_tertile"])
    if sub.empty:
        ax.text(0.5, 0.5, "No data", transform=ax.transAxes, ha="center", va="center")
        return

    quants = sorted(sub["score_quantile"].unique())
    tiers = ["High SNR", "Mid SNR", "Low SNR"]

    # SNR ranges per tier
    snr_ranges = {}
    for tier in tiers:
        t_vals = sub[sub["snr_tertile"] == tier]["snr"]
        snr_ranges[tier] = (t_vals.min(), t_vals.max())

    for tier in tiers:
        accs, cl, ch = [], [], []
        for q in quants:
            sq = sub[(sub["score_quantile"] == q) & (sub["snr_tertile"] == tier)]
            if len(sq) > 1:
                vals = sq["correct"].values
                acc = vals.mean()
                accs.append(acc * 100)
                boot = np.random.choice(vals, size=(500, len(vals)), replace=True)
                bm = boot.mean(axis=1)
                cl.append(np.percentile(bm, 2.5) * 100)
                ch.append(np.percentile(bm, 97.5) * 100)
            elif len(sq) == 1:
                v = sq["correct"].values[0] * 100
                accs.append(v); cl.append(v); ch.append(v)
            else:
                accs.append(np.nan); cl.append(np.nan); ch.append(np.nan)

        accs_arr = np.array(accs)
        mask = ~np.isnan(accs_arr)
        if mask.sum() >= 2:
            lo, hi = snr_ranges[tier]
            lbl = f"{tier} (SNR {lo:.1f}–{hi:.1f})"
            ax.plot(np.array(quants)[mask], accs_arr[mask],
                    color=SNR_TIER_COLORS[tier], linewidth=1.5, marker="o",
                    markersize=4, label=lbl)
            ax.fill_between(np.array(quants)[mask],
                            np.array(cl)[mask], np.array(ch)[mask],
                            color=SNR_TIER_COLORS[tier], alpha=0.12)

    ax.set_title(METHOD_LABELS.get(method, method.capitalize()),
                 fontsize=9, fontweight="bold", loc="center", pad=2)
    ax.set_xlabel("Score Quantile")
    ax.set_ylabel("Accuracy (%)")
    ax.set_xticks(quants)
    ax.set_xticklabels([f"Q{q}" for q in quants], fontsize=6.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="lower right", fontsize=5.5, frameon=True,
              facecolor="white", edgecolor="#cccccc", framealpha=0.85)


# ═══════════════════════════════════════════════════════════════════════════
# 4. Main
# ═══════════════════════════════════════════════════════════════════════════

def main():
    print("=" * 60)
    print("MassSNR — Supplementary Figure 3")
    print("Per-method Accuracy Stratified by SNR  (±10 Da)")
    print("=" * 60)

    # ── Load data ──
    print(f"\nLoading {CSV_PATH} ...")
    if not os.path.exists(CSV_PATH):
        print("ERROR: benchmark_10Da.csv not found.")
        sys.exit(1)
    long_df = read_and_reshape(CSV_PATH)
    print(f"  {len(long_df):,} total records")

    # ── Build figure: 2 rows × 3 columns ──
    print("\nBuilding figure …")
    fig = plt.figure(figsize=(13.5, 7.5), facecolor="white")

    gs = GridSpec(2, 3, figure=fig,
                  left=0.05, right=0.98, bottom=0.08, top=0.95,
                  hspace=0.38, wspace=0.30)

    panel_labels = ["a", "b", "c", "d", "e", "f"]

    for idx, method in enumerate(METHODS):
        row, col = divmod(idx, 3)
        ax = fig.add_subplot(gs[row, col])
        draw_method_panel(ax, long_df, method)
        add_panel_label(ax, panel_labels[idx])

    # ── Save ──
    print(f"\nSaving → {OUTPUT_PDF}")
    fig.savefig(OUTPUT_PDF, format="pdf")
    fig.savefig(OUTPUT_PNG, format="png")
    print(f"Saving → {OUTPUT_PNG}")
    print("\nDone — plot_supp_fig_3.pdf + plot_supp_fig_3.png")
    print("=" * 60)


if __name__ == "__main__":
    main()
