#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
plot_revision_figure_4.py
=========================
Revision Figure 4: MassSpecGym ±10 ppm benchmark, five-panel figure.

Self-contained: this file holds the data reshaping, the Times New Roman
style, all Panel A-E helpers, the stitched layout and the export step.
There is no helper module and no intermediate file.

  A  Accuracy vs Score quantile (left) / SNR quantile (right)
     + calibration insets (entropy)
  B  Accuracy stratified by SNR tier (Low/Mid/High) across score quantiles
     + per-bin counts table (with Welch p-values) + residual-rank inset
  C  Top-1 accuracy heatmap: match-score quantile × SNR quantile
  D  Cumulative top-1 accuracy vs fraction of queries selected, four
     confidence measures on the same queries:
       S3NR (entropy), S3NR (cosine), Passatutto EM p (entropy),
       Passatutto EM p (cosine)
  E  ROC (5-fold CV logistic regression): Score / SNR / Score+SNR

Inputs (read-only, same folder):
  benchmark_10ppm.csv      ±10 ppm benchmark
  benchmark_10ppm_em.csv   Passatutto EM p-values

Outputs (same folder, figures only; no intermediate files):
  plot_revision_figure_4.pdf
  plot_revision_figure_4.png

Run:
  python plot_revision_figure_4.py
"""

import os
import warnings

import numpy as np
import pandas as pd
from scipy import stats

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (roc_auc_score, average_precision_score,
                             brier_score_loss, log_loss, roc_curve)

# =============================================================================
# 0. Configuration
# =============================================================================

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

CSV_PATH = os.path.join(SCRIPT_DIR, "benchmark_10ppm.csv")
EM_CSV = os.path.join(SCRIPT_DIR, "benchmark_10ppm_em.csv")
OUT_PDF = os.path.join(SCRIPT_DIR, "plot_revision_figure_4.pdf")
OUT_PNG = os.path.join(SCRIPT_DIR, "plot_revision_figure_4.png")

DPI = 600
RANDOM_SEED = 42
FIG_WIDTH = 17.5
FIG_HEIGHT = 11.5

warnings.filterwarnings("ignore")

# -----------------------------------------------------------------------------
# Workaround: with bbox_inches='tight' + inset_axes in the same figure,
# matplotlib's vector backends (SVG/PDF) rasterize the colorbar bar
# (a QuadMesh with set_rasterized(True)) at the wrong size/position
# (e.g. a tiny strip at the figure's bottom-left corner instead of the
# colorbar axes). Drawing the bar as vectors (n_rasterize -> inf) keeps the
# colorbar identical in all output formats. Same Panel C colorbar settings as
# figure_pipeline_2.py (fig.colorbar(im, cax=ax_cb)).
# -----------------------------------------------------------------------------
import matplotlib.colorbar as _mpl_colorbar
_mpl_colorbar.ColorbarBase.n_rasterize = float("inf")


PALETTE = {
    "entropy":    "#1f77b4",
    "cosine":     "#ff7f0e",
    "euclidean":  "#2ca02c",
    "manhattan":  "#d62728",
    "chebyshev":  "#9467bd",
    "fidelity":   "#8c564b",
    "jaccard":    "#e377c2",
}

METHODS_ORDER = list(PALETTE.keys())
SNR_THRESHOLD = 10  # threshold for high/low SNR splitting

# The Panel A/B confidence bands draw from the global numpy RNG; a single
# fixed seed keeps every run identical.
np.random.seed(RANDOM_SEED)


# =============================================================================
# 1. Style
# =============================================================================


def set_style():
    plt.rcParams.update({
        "font.family":        "Times New Roman",
        "font.size":          13,
        "font.weight":        "bold",  # Global bolding
        "axes.labelweight":   "bold",
        "axes.titleweight":   "bold",
        "axes.titlesize":     13,
        "axes.labelsize":     12,
        "xtick.labelsize":    11,
        "ytick.labelsize":    11,
        "legend.fontsize":    10,
        "figure.facecolor":   "white",
        "axes.facecolor":     "white",
        "axes.edgecolor":     "black",
        "axes.linewidth":     1.2,
        "xtick.direction":    "in",
        "ytick.direction":    "in",
        "xtick.major.size":   4,
        "ytick.major.size":   4,
        "xtick.major.width":  1.0,
        "ytick.major.width":  1.0,
        "savefig.dpi":        DPI,
        "savefig.bbox":       "tight",
        "savefig.pad_inches": 0.05,
        "legend.frameon":     False,
    })

set_style()


def style_table(table, row_height=0.20):
    """Helper to force Times New Roman, Bold, 8pt font, and custom row heights on table cells."""
    table.auto_set_font_size(False)
    table.set_fontsize(9)  
    for (row, col), cell in table.get_celld().items():
        cell.set_text_props(fontfamily="Times New Roman", fontweight="bold")
        cell.set_height(row_height)

# =============================================================================
# 2. Data loading and reshaping
# =============================================================================


def read_and_reshape(csv_path, em_csv=None):
    """Read CSV, auto-detect methods, return long-format DataFrame.

    ``em_csv`` overrides the Passatutto EM p-value table (default:
    ``benchmark_10ppm_em.csv`` in this folder).
    """
    df = pd.read_csv(csv_path)

    dist_cols = [c for c in df.columns if c.endswith("_dist")]
    methods = sorted(set(c.replace("_dist", "") for c in dist_cols))
    methods = [m for m in methods if m in PALETTE]
    print(f"Detected methods: {methods}")

    records = []
    for m in methods:
        for _, row in df.iterrows():
            records.append({
                "method":       m,
                "match_score":  row[f"{m}_dist"],
                "rank":         row[f"{m}_rank"],
                "snr":          row[f"{m}_snr"],
                "similarity":   row[f"{m}_top1_similarity"],
                "correct":      int(row[f"{m}_rank"] == 1),
                "smiles":       row["smiles"],
                "identifier":   row["compound_identifier"],
            })

    long_df = pd.DataFrame(records)

    # Passatutto EM p-value（benchmark_{window}_em.csv，entropy + cosine，按 identifier 合并）
    if em_csv is None:
        em_csv = EM_CSV
    if os.path.exists(em_csv):
        em_cols = ["compound_identifier", "entropy_em_pvalue"]
        em_header = pd.read_csv(em_csv, nrows=0).columns
        if "cosine_em_pvalue" in em_header:
            em_cols.append("cosine_em_pvalue")
        em_df = pd.read_csv(em_csv, usecols=em_cols)
        em_df = em_df.rename(columns={"compound_identifier": "identifier"})
        long_df = long_df.merge(em_df, on="identifier", how="left")
        n_em = long_df["entropy_em_pvalue"].notna().sum()
        print(f"  Merged Passatutto EM p-value: {n_em} rows "
              f"({os.path.basename(em_csv)})")
        # −log10(p)：越大越显著（单调变换不改变单特征 ROC，但 LR 数值更稳）
        long_df["em_plot"] = -np.log10(long_df["entropy_em_pvalue"])
        long_df.loc[long_df["entropy_em_pvalue"].isna(), "em_plot"] = np.nan
        if "cosine_em_pvalue" in long_df.columns:
            n_cos = long_df["cosine_em_pvalue"].notna().sum()
            print(f"  Merged cosine EM p-value: {n_cos} rows")
            long_df["cos_em_plot"] = -np.log10(long_df["cosine_em_pvalue"])
            long_df.loc[long_df["cosine_em_pvalue"].isna(), "cos_em_plot"] = np.nan
        else:
            long_df["cosine_em_pvalue"] = np.nan
            long_df["cos_em_plot"] = np.nan
    else:
        print(f"  WARNING: {os.path.basename(em_csv)} not found — "
              "Passatutto EM lines will be skipped.")
        long_df["entropy_em_pvalue"] = np.nan
        long_df["cosine_em_pvalue"] = np.nan
        long_df["em_plot"] = np.nan
        long_df["cos_em_plot"] = np.nan

    # Derived columns
    long_df["rank_plot"] = np.log10(long_df["rank"])
    long_df["rank_plot"] = long_df["rank_plot"].replace([np.inf, -np.inf], np.nan)
    long_df["rank_neg"]  = -long_df["rank_plot"]

    # SNR plotting transform
    long_df["snr_plot"] = np.where(
        long_df["snr"] > -1,
        np.log10(1 + long_df["snr"]),
        np.nan
    )

    # SNR threshold group (binary) and fixed-boundary tiers (3-way)
    long_df["snr_group"] = np.where(long_df["snr"] >= SNR_THRESHOLD, "High", "Low")
    long_df["snr_tertile"] = pd.cut(
        long_df["snr"], bins=[0, 5, 100, 1000],
        labels=["Low SNR", "Mid SNR", "High SNR"],
        include_lowest=True
    )

    # Confidence quantiles (per method)
    long_df["score_quantile"] = long_df.groupby("method")["match_score"].transform(
        lambda x: pd.qcut(x, 10, labels=False, duplicates="drop") + 1
    )
    long_df["snr_quantile"] = long_df.groupby("method")["snr"].transform(
        lambda x: pd.qcut(x, 10, labels=False, duplicates="drop") + 1
    )

    n_dropped = long_df["snr_plot"].isna().sum()
    if n_dropped > 0:
        print(f"  Note: {n_dropped} records with SNR <= -1 excluded from SNR plots")

    return long_df, methods

# =============================================================================
# 3. Panel A - accuracy vs quantiles (+ calibration insets)
# =============================================================================


def label_panel(ax, letter, x=-0.12, y=1.05):
    """不绘制面板字母（所有 panel label 已按要求移除）。"""
    pass


def panel_a_individual(long_df, methods):
    """Panel A (Individual): Score Quantile vs Accuracy (left), SNR Quantile vs Accuracy (right)."""

    fig, (ax_left, ax_right) = plt.subplots(1, 2, figsize=(7.2, 4.2))
    fig.subplots_adjust(top=0.78, bottom=0.15, left=0.10, right=0.95, wspace=0.30)

    # --- Left: Match Score Quantile vs Accuracy ---
    _plot_accuracy_quantile(ax_left, long_df, methods, "score_quantile", "match_score",
                            xlabel="Score Quantile", calib_label="Normalized Match Score")
    # --- Right: SNR Quantile vs Accuracy ---
    _plot_accuracy_quantile(ax_right, long_df, methods, "snr_quantile", "snr",
                            xlabel="SNR Quantile", calib_label="Normalized log10(1+SNR)",
                            calib_x_col="snr_plot")

    handles, labels = ax_left.get_legend_handles_labels()
    ax_left.legend(handles, labels, loc="lower center", bbox_to_anchor=(1.15, 1.03),
                   ncol=len(handles), fontsize=8, frameon=True,
                   facecolor="white", edgecolor="#cccccc", framealpha=0.85)

    label_panel(ax_left, "A", x=-0.15, y=1.12)  
    return fig


def _plot_accuracy_quantile(ax, long_df, methods, q_col, raw_col, xlabel, calib_label, calib_x_col=None):
    """Plot Accuracy vs Quantile + calibration inset on given axis."""
    all_methods_sub = long_df.dropna(subset=[q_col, "correct", raw_col])

    for m in METHODS_ORDER:
        if m not in methods:
            continue
        sub = all_methods_sub[all_methods_sub["method"] == m]
        if len(sub) < 40:
            continue
        c = PALETTE[m]

        quants = sorted(sub[q_col].unique())
        accs = []
        cis_low = []
        cis_high = []
        for q in quants:
            sq = sub[sub[q_col] == q]
            vals = sq["correct"].values
            acc = vals.mean()
            accs.append(acc * 100)
            if len(vals) > 1:
                boot = np.random.choice(vals, size=(500, len(vals)), replace=True)
                bm = boot.mean(axis=1)
                cis_low.append(np.percentile(bm, 2.5) * 100)
                cis_high.append(np.percentile(bm, 97.5) * 100)
            else:
                cis_low.append(acc * 100)
                cis_high.append(acc * 100)

        # Removed correlation coefficients from legend labels
        ax.plot(quants, accs, color=c, linewidth=2, label=f"{m.capitalize()}")
        ax.fill_between(quants, cis_low, cis_high, color=c, alpha=0.15)

    ax.set_xlabel(xlabel, fontsize=11, fontweight="bold")
    ax.set_ylabel("Accuracy (%)", fontsize=11, fontweight="bold")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # --- Calibration inset ---
    ax_ins = inset_axes(ax, width="100%", height="100%",
                        bbox_to_anchor=(0.58, 0.18, 0.38, 0.35),
                        bbox_transform=ax.transAxes,
                        borderpad=0)
    calib_sub = all_methods_sub[all_methods_sub["method"] == "entropy"]
    _draw_calibration(ax_ins, calib_sub, q_col, raw_col, calib_label, x_col=calib_x_col,
                      title="Calibration (entropy)")


def _draw_calibration(ax_ins, sub, q_col, raw_col, label, x_col=None, title="Calibration"):
    """Draw calibration plot: Observed Accuracy vs Normalized Confidence
    (scatter points only; no fit curve, no y=x diagonal)."""
    if x_col is None:
        x_col = raw_col

    quants = sorted(sub[q_col].unique())
    confs = []
    accs = []
    for q in quants:
        sq = sub[sub[q_col] == q]
        accs.append(sq["correct"].mean())
        confs.append(sq[x_col].mean())

    confs = np.array(confs)
    accs = np.array(accs)

    c_min, c_max = confs.min(), confs.max()
    if c_max - c_min > 1e-10:
        conf_norm = (confs - c_min) / (c_max - c_min)
    else:
        conf_norm = np.zeros_like(confs)

    ax_ins.plot(conf_norm, accs, "o", color="#333333", markersize=4)
    ax_ins.set_xlim(-0.05, 1.05)
    ax_ins.set_ylim(-0.05, 1.05)
    ax_ins.set_xlabel(label, fontsize=10.0, fontweight="bold")
    ax_ins.set_ylabel("Observed Acc.", fontsize=10.0, fontweight="bold")
    ax_ins.tick_params(labelsize=9)
    ax_ins.spines["top"].set_visible(False)
    ax_ins.spines["right"].set_visible(False)
    ax_ins.set_title(title, fontsize=9, fontweight="bold", family="Times New Roman")

# =============================================================================
# 4. Panel B - accuracy stratified by SNR
# =============================================================================


def _format_p_val(p_val):
    """Format p-value using scientific notation for small values and standard decimals for larger ones."""
    if p_val is None or np.isnan(p_val):
        return ""
    if p_val < 0.001:
        return f"{p_val:.1e}"
    return f"{p_val:.2f}"

SNR_TIER_COLORS = {"High SNR": "#d62728", "Mid SNR": "#7f7f7f", "Low SNR": "#1f77b4"}


def _b_side_snr(ax, ax_tbl, long_df, inset_bbox=(0.60, 0.15, 0.35, 0.24),
                inset_compact=False):
    """原 Panel B：Score Quantile × SNR 三分组的 Accuracy 分层 + 数值标注 +
    计数/显著性表 + 残差 inset（独立与拼接图共用）。

    ``inset_bbox`` 为残差 inset 在坐标轴内的相对位置 (x, y, w, h)；窗口间
    accuracy 水平不同，可据此避让曲线。
    """
    sub = long_df.dropna(subset=["score_quantile", "correct",
                                 "snr_tertile", "rank_plot"]).copy()
    if sub.empty:
        return

    quants = sorted(sub["score_quantile"].unique())
    tiers = ["High SNR", "Mid SNR", "Low SNR"]

    snr_ranges = {}
    for tier in tiers:
        t_vals = sub[sub["snr_tertile"] == tier]["snr"]
        snr_ranges[tier] = (t_vals.min(), t_vals.max())

    counts_table = {tier: [] for tier in tiers}
    sig_table = []
    for tier in tiers:
        accs, cl, ch = [], [], []
        for q in quants:
            sq = sub[(sub["score_quantile"] == q) & (sub["snr_tertile"] == tier)]
            counts_table[tier].append(len(sq))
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
            label = f"{tier} (SNR {lo:.1f}-{hi:.1f})"
            ax.plot(np.array(quants)[mask], accs_arr[mask],
                    color=SNR_TIER_COLORS[tier], linewidth=2, marker="o",
                    markersize=6, label=label)
            ax.fill_between(np.array(quants)[mask],
                            np.array(cl)[mask], np.array(ch)[mask],
                            color=SNR_TIER_COLORS[tier], alpha=0.15)
            for qi, a in zip(np.array(quants)[mask], accs_arr[mask]):
                if tier == "High SNR":
                    xytext, va = (0, 8), "bottom"
                elif tier == "Mid SNR":
                    xytext, va = ((0, 8) if qi <= 4 else (0, -8),
                                  "bottom" if qi <= 4 else "top")
                else:
                    xytext, va = ((0, 8) if qi <= 8 else (0, -14),
                                  "bottom" if qi <= 8 else "top")
                ax.annotate(f"{a:.1f}", (qi, a), textcoords="offset points",
                            xytext=xytext, fontsize=8.5, ha="center", va=va,
                            color=SNR_TIER_COLORS[tier], fontweight="bold",
                            family="Times New Roman")

    for q in quants:
        sq_high = sub[(sub["score_quantile"] == q) &
                      (sub["snr_tertile"] == "High SNR")]
        sq_low = sub[(sub["score_quantile"] == q) &
                     (sub["snr_tertile"] == "Low SNR")]
        if len(sq_high) > 1 and len(sq_low) > 1:
            _, p_val = stats.ttest_ind(sq_high["correct"].values,
                                       sq_low["correct"].values,
                                       equal_var=False)
            sig_table.append(_format_p_val(p_val))
        else:
            sig_table.append("")

    tbl_data = []
    row_lbls = []
    for tier in tiers:
        row_lbls.append(tier.split()[0])
        tbl_data.append([str(c) for c in counts_table[tier]])
    row_lbls.append("P-val")
    tbl_data.append(sig_table)

    table = ax_tbl.table(cellText=tbl_data, rowLabels=row_lbls,
                         loc="center", cellLoc="center")
    style_table(table)
    n_cols = len(tbl_data[0])
    for i, tier in enumerate(tiers):
        for j in range(n_cols):
            if (i, j) in table.get_celld():
                table[i, j].set_facecolor(SNR_TIER_COLORS[tier])
                table[i, j].set_alpha(0.12)

    ax.set_xlabel("Score Quantile", fontsize=13, fontweight="bold")
    ax.set_ylabel("Accuracy (%)", fontsize=13, fontweight="bold")
    ax.set_xticks(quants)
    ax.set_xticklabels([f"Q{f}" for f in quants], fontsize=10, fontweight="bold")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.46, -0.13), ncol=3,
              fontsize=9, frameon=True, facecolor="white",
              edgecolor="#cccccc", framealpha=0.85)

    if inset_bbox is None:      # 曲线占满画面时（如窄窗口）可省略 inset
        return
    ax_res = inset_axes(ax, width="100%", height="100%",
                        bbox_to_anchor=inset_bbox,
                        bbox_transform=ax.transAxes, borderpad=0)
    _draw_residual_rank(ax_res, sub, compact=inset_compact)


def panel_b_stratified(long_df, methods, inset_bbox=(0.60, 0.15, 0.35, 0.24),
                       inset_compact=False):
    """Panel B（原版）：Accuracy Stratified by SNR + table + residual inset。"""
    fig = plt.figure(figsize=(5.7, 5.2))
    gsB = GridSpec(2, 1, figure=fig, height_ratios=[2.7, 1.0], hspace=0.32,
                   left=0.12, right=0.95, bottom=0.12, top=0.90)
    ax = fig.add_subplot(gsB[0])
    ax_tbl = fig.add_subplot(gsB[1])
    ax_tbl.axis("off")
    _b_side_snr(ax, ax_tbl, long_df, inset_bbox=inset_bbox,
                inset_compact=inset_compact)
    label_panel(ax, "B")
    return fig


def _draw_residual_rank(ax, sub, x_col="snr_plot", xlabel="log10(1+SNR)",
                        compact=False):
    """Inset: Residual Rank (unexplained by Score) vs significance (SNR 或 EM)。

    ``compact=True`` 隐藏 inset 的 x 轴标签与刻度文字（嵌入拼接图、下方空间
    不足时使用，避免与母图的 x 刻度重叠）。
    """
    sub2 = sub.dropna(subset=["match_score", "rank_plot", x_col]).copy()
    if len(sub2) < 50:
        return

    X = sub2[["match_score"]].values
    y = sub2["rank_plot"].values
    lr = LinearRegression().fit(X, y)
    sub2["expected_rank"] = lr.predict(X)
    sub2["residual"] = y - sub2["expected_rank"]

    try:
        sub2["sig_bin"] = pd.qcut(sub2[x_col], 20, labels=False, duplicates="drop")
    except Exception:
        return

    bins = sorted(sub2["sig_bin"].unique())
    centers, means_res, cl, ch = [], [], [], []
    for b in bins:
        bd = sub2[sub2["sig_bin"] == b]
        centers.append(bd[x_col].mean())
        rv = bd["residual"].values
        means_res.append(np.mean(rv))
        if len(rv) > 1:
            boot = np.random.choice(rv, size=(500, len(rv)), replace=True)
            bm = boot.mean(axis=1)
            cl.append(np.percentile(bm, 2.5))
            ch.append(np.percentile(bm, 97.5))
        else:
            cl.append(np.mean(rv)); ch.append(np.mean(rv))

    ax.plot(centers, means_res, color="#333333", linewidth=1.8)
    ax.fill_between(centers, cl, ch, color="#333333", alpha=0.15)
    ax.axhline(y=0, color="grey", linewidth=0.6, linestyle="--")

    rho, pv = stats.spearmanr(sub2[x_col], sub2["residual"])
    p_str = f"P = {pv:.2e}" if pv > 0 else "P < 1e-300"
    ax.set_title(f"ρ = {rho:+.3f}   {p_str}", fontsize=10.0, loc="center",
                 pad=1, color="black", fontweight="bold",
                 family="Times New Roman")

    ax.set_xlabel("" if compact else xlabel, fontsize=10.0, fontweight="bold")
    ax.set_ylabel("Residual", fontsize=10.0, fontweight="bold")
    ax.tick_params(labelsize=9)
    if compact:
        ax.tick_params(labelbottom=False, bottom=False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

# =============================================================================
# 5. Panel D - cumulative accuracy curves
# =============================================================================
SIG_CURVE_COLORS = {"SNR": "#d62728",
                    "SNR (cosine)": "#9467bd",
                    "EM p (entropy)": "#ff7f0e",
                    "EM p (cosine)": "#1f77b4"}


def _draw_panel_f(ax, long_df, min_frac=0.05):
    """累积精度曲线：x = 按显著性从高到低选中的 query 比例，y = 选中集
    top-1 正确率。曲线：SNR（红，entropy）、SNR（紫，cosine）、
    Passatutto EM p（橙，entropy）、Passatutto EM p（蓝，cosine）；
    灰虚线 = 全体正确率。无 Score 线、无阈值表、无 title；x 轴从
    min_frac 起——去掉最左侧样本量过少导致的 EM accuracy 反常段
    （如 p<=5e-5 仅 20 个 query 的 65% 低点）。"""
    sub = long_df[long_df["method"] == "entropy"].copy()
    if len(sub) < 100:
        return
    y_all = sub["correct"].values.astype(float)
    acc_all = float(y_all.mean())

    def cumulative(vals, lower_better, y_curve=None):
        y_use = y_all if y_curve is None else np.asarray(y_curve, dtype=float)
        m = ~np.isnan(vals) & ~np.isnan(y_use)
        v, y = vals[m], y_use[m]
        order = np.argsort(v) if lower_better else np.argsort(-v)
        y_s = y[order]
        n = len(y_s)
        if n == 0:            # e.g. EM p-values not merged for this window
            return np.array([]), np.array([])
        fracs = np.linspace(1 / n, 1.0, 200)
        ks = np.maximum(1, (fracs * n).astype(int))
        return fracs, np.array([y_s[:k].mean() for k in ks])

    # cosine 方法自己的 S³NR（cosine top-1 的 SNR），按 identifier 对齐到
    # entropy 子集；用于和 entropy SNR 在同一批 query 上比较。
    cos_snr = None
    cos_correct = None
    if "cosine" in set(long_df["method"]):
        cos_rows = long_df[long_df["method"] == "cosine"]
        cos_by_id = cos_rows.set_index("identifier")[["snr", "correct"]]
        cos_snr = sub["identifier"].map(cos_by_id["snr"]).values
        # cosine 曲线必须用 cosine 自己的 rank==1 标签，不能用 entropy 的 correct
        cos_correct = sub["identifier"].map(cos_by_id["correct"]).values

    curves = [("SNR", sub["snr"].values, False, None, "SNR", "SNR")]
    if cos_snr is not None:
        curves.append(("SNR (cosine)", cos_snr, False, cos_correct,
                       "SNR (cosine)", "SNR (cosine)"))
    curves.append(("EM p (entropy)", sub["entropy_em_pvalue"].values, True,
                   None, "EM p (entropy)", "EM p (entropy)"))
    if "cosine_em_pvalue" in sub.columns and sub["cosine_em_pvalue"].notna().any():
        curves.append(("EM p (cosine)", sub["cosine_em_pvalue"].values, True,
                       cos_correct, "EM p (cosine)", "EM p (cosine)"))
    for _, vals, lb, y_curve, label, color_key in curves:
        fracs, accs = cumulative(vals, lb, y_curve)
        mask = fracs >= min_frac
        ax.plot(fracs[mask], accs[mask], color=SIG_CURVE_COLORS[color_key],
                linewidth=2.2, label=label)
    ax.axhline(acc_all, color="grey", linewidth=1.0, linestyle="--",
               label=f"Overall ({acc_all:.1%})")
    ax.set_xlabel("Fraction of queries selected "
                  "(most significant first)", fontsize=12, fontweight="bold")
    ax.set_ylabel("Top-1 Accuracy", fontsize=12, fontweight="bold")
    ax.set_xlim(min_frac, 1.0)
    ax.set_ylim(0.55, 1.0)
    ax.legend(loc="lower left", fontsize=10, frameon=True,
              facecolor="white", edgecolor="#cccccc", framealpha=0.85)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

# =============================================================================
# 6. Panel E - ROC (logistic regression)
# =============================================================================
ROC_PREDICTORS = [
    ("Score Only",      ["match_score"],            "#1f77b4"),
    ("SNR Only",        ["snr_plot"],               "#2ca02c"),
    ("Score + SNR",     ["match_score", "snr_plot"], "#d62728"),
]


def _roc_metrics(y_true, y_prob):
    """单个预测变量的 ROC 相关指标。"""
    return {
        "auc":   roc_auc_score(y_true, y_prob),
        "pr":    average_precision_score(y_true, y_prob),
        "brier": brier_score_loss(y_true, y_prob),
        "ll":    log_loss(y_true, y_prob),
    }


def _run_lr_cv(X, y, n_splits=5, seed=42):
    """5-fold stratified CV with LogisticRegression. Returns pooled y_true, y_pred_prob."""
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    y_true_all, y_prob_all = [], []

    for train_idx, val_idx in skf.split(X, y):
        X_train, X_val = X[train_idx], X[val_idx]
        y_train = y[train_idx]

        scaler = StandardScaler()
        X_train_s = scaler.fit_transform(X_train)
        X_val_s   = scaler.transform(X_val)

        model = LogisticRegression(solver="lbfgs", max_iter=5000, random_state=seed)
        model.fit(X_train_s, y_train)
        y_prob = model.predict_proba(X_val_s)[:, 1]

        y_true_all.extend(y[val_idx])
        y_prob_all.extend(y_prob)

    return np.array(y_true_all), np.array(y_prob_all)


def _bootstrap_roc(y_true, y_prob, n_boot=200, seed=42):
    """Bootstrap ROC curves, return (mean_fpr, tprs, mean_tpr, tpr_low, tpr_high)."""
    rng = np.random.RandomState(seed)
    n = len(y_true)
    base_fpr = np.linspace(0, 1, 100)
    tprs = []

    for _ in range(n_boot):
        idx = rng.choice(n, n, replace=True)
        yt, yp = y_true[idx], y_prob[idx]
        if len(np.unique(yt)) < 2:
            continue
        fpr, tpr, _ = roc_curve(yt, yp)
        tpr_interp = np.interp(base_fpr, fpr, tpr)
        tpr_interp[0] = 0.0
        tprs.append(tpr_interp)

    tprs = np.array(tprs)
    mean_tpr = np.mean(tprs, axis=0)
    ci_lo  = np.percentile(tprs, 2.5, axis=0)
    ci_hi = np.percentile(tprs, 97.5, axis=0)

    return base_fpr, tprs, mean_tpr, ci_lo, ci_hi


def _draw_panel_d(ax, sub, draw_table=True):
    """Panel D 核心绘图：Score Only / SNR Only / Passatutto EM / Score+SNR 四条
    ROC 曲线（5-fold CV 逻辑回归）+ 95% bootstrap CI + 指标表。"""
    if len(sub) < 100:
        return

    y = sub["correct"].values
    results = {}
    for name, feats, color in ROC_PREDICTORS:
        X = sub[feats].values
        if np.isnan(X).any():
            continue
        yt, yp = _run_lr_cv(X, y)
        results[name] = (color, yt, yp, _roc_metrics(yt, yp))

    ax.plot([0, 1], [0, 1], "--", color="grey", linewidth=0.8, label="Chance")
    for name, (color, yt, yp, m) in results.items():
        fpr, _, tpr_mean, tpr_lo, tpr_hi = _bootstrap_roc(yt, yp)
        ax.fill_between(fpr, tpr_lo, tpr_hi, color=color, alpha=0.15)
        ax.plot(fpr, tpr_mean, color=color, linewidth=2,
                label=f"{name} (AUC={m['auc']:.3f})")

    # Axis labels fontsize: 10 → 12
    ax.set_xlabel("False Positive Rate", fontsize=13, fontweight="bold")
    ax.set_ylabel("True Positive Rate", fontsize=13, fontweight="bold")

    ax.legend(loc="upper left", bbox_to_anchor=(0.02, 0.99), ncol=1,
              fontsize=9, frameon=True, facecolor="white",
              edgecolor="#cccccc", framealpha=0.85)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    if not draw_table:
        return

    # Inset table（右下侧，Metric × 3 个预测变量）
    ax_tbl = inset_axes(ax, width="100%", height="100%",
                        bbox_to_anchor=(0.50, 0.01, 0.48, 0.42),
                        bbox_transform=ax.transAxes,
                        borderpad=0)
    ax_tbl.axis("off")

    col_labels = ["Metric", "Score", "SNR", "Score+SNR"]
    metrics_rows = [
        ("ROC AUC", "auc", "{:.4f}"),
        ("PR AUC",  "pr",  "{:.4f}"),
        ("Brier",   "brier", "{:.4f}"),
        ("LogLoss", "ll",  "{:.4f}"),
    ]
    tbl_data = []
    for name, key, fmt in metrics_rows:
        row = [name]
        for pred_name, (color, yt, yp, m) in results.items():
            row.append(fmt.format(m[key]))
        tbl_data.append(row)

    table = ax_tbl.table(cellText=tbl_data, colLabels=col_labels, loc="center",
                         cellLoc="center")
    style_table(table, row_height=0.14)
    for j in range(len(col_labels)):
        table[0, j].set_facecolor("#e0e0e0")

# =============================================================================
# 7. Figure 4 - stitched layout (A | B / C | D | E)
# =============================================================================


def _draw_panel_a(fig, gsA, long_df, methods):
    """Two sub-panels: accuracy by score quantile and by SNR quantile."""
    ax_left = fig.add_subplot(gsA[0, 0])
    ax_right = fig.add_subplot(gsA[0, 1])

    _plot_accuracy_quantile(
        ax_left, long_df, methods, "score_quantile", "match_score",
        xlabel="Score Quantile", calib_label="Normalized Match Score")
    _plot_accuracy_quantile(
        ax_right, long_df, methods, "snr_quantile", "snr",
        xlabel="SNR Quantile", calib_label="Normalized log10(1+SNR)",
        calib_x_col="snr_plot")

    handles, labels = ax_left.get_legend_handles_labels()
    ax_left.legend(handles, labels, loc="lower center",
                   bbox_to_anchor=(1.15, 1.03), ncol=len(handles), fontsize=8,
                   frameon=True, facecolor="white", edgecolor="#cccccc",
                   framealpha=0.85)
    label_panel(ax_left, "A", x=-0.15, y=1.12)


def _draw_panel_c(fig, gsC, long_df):
    ax = fig.add_subplot(gsC[0])
    ax_cb = fig.add_subplot(gsC[1])

    sub = long_df.dropna(subset=["snr", "correct"]).copy()
    if sub.empty:
        return

    sub["score_q10"] = pd.qcut(sub["match_score"], 10, labels=False,
                               duplicates="drop")
    sub["snr_q10"] = pd.qcut(sub["snr"], 10, labels=False, duplicates="drop")
    score_bins = sorted(sub["score_q10"].dropna().unique())
    snr_bins = sorted(sub["snr_q10"].dropna().unique())
    n_s, n_n = len(score_bins), len(snr_bins)

    heatmap = np.full((n_n, n_s), np.nan)
    for si, sb in enumerate(score_bins):
        for ni, nb in enumerate(snr_bins):
            mask = (sub["score_q10"] == sb) & (sub["snr_q10"] == nb)
            if mask.sum() > 0:
                heatmap[ni, si] = sub.loc[mask, "correct"].mean()

    im = ax.imshow(np.ma.masked_invalid(heatmap), origin="lower", aspect="auto",
                   extent=(0.5, n_s + 0.5, 0.5, n_n + 0.5),
                   cmap="RdBu", vmin=0, vmax=1, interpolation="nearest")

    for si in range(n_s):
        for ni in range(n_n):
            if not np.isnan(heatmap[ni, si]):
                val = heatmap[ni, si]
                ax.text(si + 1, ni + 1, f"{val:.2f}", ha="center", va="center",
                        fontsize=8.5, fontweight="bold",
                        family="Times New Roman",
                        color="white" if abs(val - 0.5) > 0.3 else "black")

    xs = np.arange(1, n_s + 1)
    ys = np.arange(1, n_n + 1)
    ax.set_xlim(0.5, n_s + 0.5)
    ax.set_ylim(0.5, n_n + 0.5)
    ax.set_xticks(xs)
    ax.set_yticks(ys)
    ax.set_xticklabels([f"Q{i}" for i in xs], fontsize=9, fontweight="bold")
    ax.set_yticklabels([f"Q{i}" for i in ys], fontsize=9, fontweight="bold")
    ax.set_xlabel("Match Score Quantile", fontsize=12, fontweight="bold")
    ax.set_ylabel("SNR Quantile", fontsize=12, fontweight="bold")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    cbar = fig.colorbar(im, cax=ax_cb)
    cbar.set_label("Top-1 Accuracy", fontsize=10, fontweight="bold")
    cbar.ax.tick_params(labelsize=9)
    label_panel(ax, "C")


def render_stitched(long_df, methods):
    fig = plt.figure(figsize=(FIG_WIDTH, FIG_HEIGHT), facecolor="white")
    gs = GridSpec(2, 3, figure=fig,
                  left=0.04, right=0.99, bottom=0.06, top=0.92,
                  hspace=0.34, wspace=0.22, height_ratios=[1.0, 1.0])

    # Row 1, cols 0-1: Panel A
    _draw_panel_a(fig, gs[0, 0:2].subgridspec(1, 2, wspace=0.30), long_df, methods)

    # Row 1, col 2: Panel B (plot + counts table)
    gsB = gs[0, 2].subgridspec(2, 1, height_ratios=[2.7, 1.0], hspace=0.32)
    axB = fig.add_subplot(gsB[0])
    axB_tbl = fig.add_subplot(gsB[1])
    axB_tbl.axis("off")
    # 10 ppm accuracy 整体偏高，残差 inset 放到右下空白处避让 Low-SNR 曲线
    _b_side_snr(axB, axB_tbl, long_df, inset_bbox=None)
    label_panel(axB, "B")

    # Row 2, col 0: Panel C
    _draw_panel_c(fig, gs[1, 0].subgridspec(1, 2, width_ratios=[18, 1],
                                            wspace=0.08), long_df)

    # Row 2, col 1: Panel D – S3NR / EM p cumulative accuracy (entropy + cosine)
    axD = fig.add_subplot(gs[1, 1])
    _draw_panel_f(axD, long_df)
    label_panel(axD, "D")

    # Row 2, col 2: Panel E – ROC (entropy)
    axE = fig.add_subplot(gs[1, 2])
    sub_d = long_df[long_df["method"] == "entropy"].dropna(
        subset=["match_score", "snr_plot", "correct"]).copy()
    _draw_panel_d(axE, sub_d, draw_table=True)
    label_panel(axE, "E")

    return fig

# =============================================================================
# 8. Main
# =============================================================================


def main():
    print("=" * 70)
    print("Revision Figure 4 - MassSpecGym +/-10 ppm (Fig. 2A-2E layout)")
    print("=" * 70)

    print(f"\n[1/4] Reading benchmark: {os.path.basename(CSV_PATH)}")
    long_df, methods = read_and_reshape(CSV_PATH, em_csv=EM_CSV)
    print(f"  {len(long_df)} records, {len(methods)} methods")
    print(f"  Overall Top-1 Accuracy: {long_df['correct'].mean():.4f}")

    print("\n[2/4] Building Panels A-B in memory (no files written)...")
    # Panel A/B confidence bands draw from the global numpy RNG.  Building the
    # corresponding individual panels first (in memory only; nothing is saved)
    # keeps the bootstrap draws of the stitched figure identical to the
    # reference export.  Panels C-E do not touch the global RNG.
    fig_panel = panel_a_individual(long_df, methods)
    plt.close(fig_panel)
    fig_panel = panel_b_stratified(long_df, methods,
                                   inset_bbox=(0.62, 0.02, 0.30, 0.20),
                                   inset_compact=True)
    plt.close(fig_panel)

    print("\n[3/4] Stitching Fig. 2A-2E...")
    fig_final = render_stitched(long_df, methods)

    print("\n[4/4] Exporting stitched figure...")
    fig_final.savefig(OUT_PDF, dpi=DPI)
    print(f"  PDF: {OUT_PDF}")
    fig_final.savefig(OUT_PNG, dpi=DPI)
    print(f"  PNG: {OUT_PNG}")

    print("\nDone!")
    print("=" * 70)


if __name__ == "__main__":
    main()

