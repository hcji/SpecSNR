#!/usr/bin/env python3
"""
Publication-quality multi-panel figure (Nature Methods style) demonstrating
that SNR provides a more reliable confidence estimate than raw match score.

Fully automatic: reads CSV → processes → generates panels → stitches → exports.

Adapted for 5 Da benchmark data.
Styling parameters synced with figure_pipeline_2.py (Times New Roman, bold, etc.)

Layout (v6, 3×3):
  Row 1:  Panel A (Score/SNR vs Accuracy)  |  Panel B (Score Quantile × SNR 分层)
  Row 2:  Panel C (heatmap)  |  Panel D (SNR vs EM p 累积精度)  |  Panel E (ROC)
  Row 3:  Panel F (示例1: EM 高置信但错)  |  Panel G (示例2: EM 低置信但 SNR 高且对)
          |  Panel H (Top-1 Similarity vs SNR)
"""

import os, warnings
import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import kruskal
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
from statsmodels.nonparametric.smoothers_lowess import lowess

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

# =============================================================================
# 0. Configuration
# =============================================================================

CSV_PATH = os.path.join(os.path.dirname(__file__), "..", "analysis",
                        "MassSpecGym_Matching", "benchmark_5Da.csv")
OUT_DIR = os.path.join(os.path.dirname(__file__), "..", "analysis", "MassSpecGym_5Da")
DPI = 600
FIG_WIDTH = 17.5  # inches
FIG_HEIGHT = 18.0  # 三行 3×3 布局（A|B / C|D|E / F|G|H）

# Fixed color palette – same colors in every panel, legend order consistent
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

os.makedirs(OUT_DIR, exist_ok=True)

# =============================================================================
# 1. Global matplotlib style – Times New Roman & Bold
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
# 2. Read data & auto-detect methods
# =============================================================================

def read_and_reshape(csv_path):
    """Read CSV, auto-detect methods, return long-format DataFrame."""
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

    # Passatutto EM p-value（benchmark_5Da_em.csv，entropy 方法，按 identifier 合并）
    em_csv = os.path.join(os.path.dirname(__file__), "..", "analysis",
                          "MassSpecGym_Matching", "benchmark_5Da_em.csv")
    if os.path.exists(em_csv):
        em_df = pd.read_csv(em_csv, usecols=["compound_identifier",
                                             "entropy_em_pvalue"])
        em_df = em_df.rename(columns={"compound_identifier": "identifier"})
        long_df = long_df.merge(em_df, on="identifier", how="left")
        n_em = long_df["entropy_em_pvalue"].notna().sum()
        print(f"  Merged Passatutto EM p-value: {n_em} rows "
              f"(benchmark_5Da_em.csv)")
        # −log10(p)：越大越显著（单调变换不改变单特征 ROC，但 LR 数值更稳）
        long_df["em_plot"] = -np.log10(long_df["entropy_em_pvalue"])
        long_df.loc[long_df["entropy_em_pvalue"].isna(), "em_plot"] = np.nan
    else:
        print("  WARNING: benchmark_5Da_em.csv not found — "
              "Passatutto EM line will be skipped.")
        long_df["em_plot"] = np.nan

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
# 3. Helper: panel label (No-op — 图中不显示字母)
# =============================================================================

def label_panel(ax, letter, x=-0.12, y=1.05):
    """不绘制面板字母（所有 panel label 已按要求移除）。"""
    pass


# =============================================================================
# 4. P-value Formatting Helper
# =============================================================================

def _format_p_val(p_val):
    """Format p-value using scientific notation for small values and standard decimals for larger ones."""
    if p_val is None or np.isnan(p_val):
        return ""
    if p_val < 0.001:
        return f"{p_val:.1e}"
    return f"{p_val:.2f}"


# =============================================================================
# 5. Panel B – Accuracy Stratified by Significance (SNR | Passatutto EM 双版)
# =============================================================================

# =============================================================================
# 5. Panel B - S3NR vs Passatutto EM: 5 Da top-1 accuracy threshold comparison
# =============================================================================
#
# Old EM-stratified version removed: EM p is a monotone transform of the match
# score, so stratifying score-quantiles by EM p degenerates into stratifying
# by score and is not an independent comparison.
# Replacement: compare the two significance measures directly on
# "threshold selection -> top-1 accuracy":
#   cumulative accuracy curve: x = fraction of queries selected (most
#   significant first), y = top-1 accuracy of the selected set;
#   curves: S3NR (red), Passatutto EM p (orange), Score baseline (blue);
#   grey dashed = overall accuracy. Inset table lists key thresholds.

# =============================================================================
# 5. Panel B – 原版恢复：Accuracy Stratified by SNR（含计数表与残差 inset）
# =============================================================================

SNR_TIER_COLORS = {"High SNR": "#d62728", "Mid SNR": "#7f7f7f", "Low SNR": "#1f77b4"}


def _b_side_snr(ax, ax_tbl, long_df):
    """原 Panel B：Score Quantile × SNR 三分组的 Accuracy 分层 + 数值标注 +
    计数/显著性表 + 残差 inset（独立与拼接图共用）。"""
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

    ax_res = inset_axes(ax, width="100%", height="100%",
                        bbox_to_anchor=(0.60, 0.15, 0.35, 0.24),
                        bbox_transform=ax.transAxes, borderpad=0)
    _draw_residual_rank(ax_res, sub)


def panel_b_stratified(long_df, methods):
    """Panel B（原版）：Accuracy Stratified by SNR + table + residual inset。"""
    fig = plt.figure(figsize=(5.7, 5.2))
    gsB = GridSpec(2, 1, figure=fig, height_ratios=[2.7, 1.0], hspace=0.32,
                   left=0.12, right=0.95, bottom=0.12, top=0.90)
    ax = fig.add_subplot(gsB[0])
    ax_tbl = fig.add_subplot(gsB[1])
    ax_tbl.axis("off")
    _b_side_snr(ax, ax_tbl, long_df)
    label_panel(ax, "B")
    return fig


# =============================================================================
# Panel F – SNR vs Passatutto EM p：5 Da top-1 正确率累积精度曲线（新 panel）
# =============================================================================

SIG_CURVE_COLORS = {"SNR": "#d62728", "EM p": "#ff7f0e"}


def _draw_panel_f(ax, long_df, min_frac=0.05):
    """累积精度曲线：x = 按显著性从高到低选中的 query 比例，y = 选中集
    top-1 正确率。曲线：SNR（红）、Passatutto EM p（橙）；灰虚线 = 全体
    正确率。无 Score 线、无阈值表、无 title；x 轴从 min_frac 起——去掉
    最左侧样本量过少导致的 EM accuracy 反常段（如 p<=5e-5 仅 20 个 query
    的 65% 低点）。"""
    sub = long_df[long_df["method"] == "entropy"].copy()
    if len(sub) < 100:
        return
    y_all = sub["correct"].values.astype(float)
    acc_all = float(y_all.mean())

    def cumulative(vals, lower_better):
        m = ~np.isnan(vals)
        v, y = vals[m], y_all[m]
        order = np.argsort(v) if lower_better else np.argsort(-v)
        y_s = y[order]
        n = len(y_s)
        fracs = np.linspace(1 / n, 1.0, 200)
        ks = np.maximum(1, (fracs * n).astype(int))
        return fracs, np.array([y_s[:k].mean() for k in ks])

    for name, vals, lb in [("SNR", sub["snr"].values, False),
                           ("EM p", sub["entropy_em_pvalue"].values, True)]:
        fracs, accs = cumulative(vals, lb)
        mask = fracs >= min_frac
        ax.plot(fracs[mask], accs[mask], color=SIG_CURVE_COLORS[name],
                linewidth=2.2, label=name)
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


def panel_f_curves(long_df):
    """Panel D（新标签）：SNR vs Passatutto EM p 的 5 Da top-1 正确率累积曲线。"""
    fig, ax = plt.subplots(figsize=(5.7, 4.6))
    fig.subplots_adjust(left=0.10, right=0.95, bottom=0.12, top=0.90)
    _draw_panel_f(ax, long_df)
    label_panel(ax, "D")
    return fig


def _draw_residual_rank(ax, sub, x_col="snr_plot", xlabel="log10(1+SNR)"):
    """Inset: Residual Rank (unexplained by Score) vs significance (SNR 或 EM)。"""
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

    ax.set_xlabel(xlabel, fontsize=10.0, fontweight="bold")
    ax.set_ylabel("Residual", fontsize=10.0, fontweight="bold")
    ax.tick_params(labelsize=9)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def panel_c_heatmap(long_df, methods):
    """Q1-Q10 heatmap: Match Score vs SNR quantile, colored by Top-1 Accuracy."""
    fig = plt.figure(figsize=(5.7, 4.0))
    gs = GridSpec(1, 2, figure=fig, width_ratios=[18, 1], wspace=0.08,
                  left=0.12, right=0.88, bottom=0.15, top=0.90)
    ax = fig.add_subplot(gs[0])
    ax_cb = fig.add_subplot(gs[1])

    sub = long_df.dropna(subset=["snr", "correct"]).copy()
    if sub.empty:
        return fig

    try:
        sub["score_q10"] = pd.qcut(sub["match_score"], 10, labels=False, duplicates="drop")
        sub["snr_q10"]   = pd.qcut(sub["snr"], 10, labels=False, duplicates="drop")
    except Exception:
        return fig

    score_bins = sorted(sub["score_q10"].dropna().unique())
    snr_bins   = sorted(sub["snr_q10"].dropna().unique())
    n_s, n_n = len(score_bins), len(snr_bins)

    heatmap = np.full((n_n, n_s), np.nan)
    for si, sb in enumerate(score_bins):
        for ni, nb in enumerate(snr_bins):
            mask = (sub["score_q10"] == sb) & (sub["snr_q10"] == nb)
            if mask.sum() > 0:
                heatmap[ni, si] = sub.loc[mask, "correct"].mean()

    im = ax.imshow(
        np.ma.masked_invalid(heatmap),
        origin="lower", aspect="auto",
        extent=(0.5, n_s + 0.5, 0.5, n_n + 0.5),
        cmap="RdBu", vmin=0, vmax=1, interpolation="nearest",
    )

    for si in range(n_s):
        for ni in range(n_n):
            if not np.isnan(heatmap[ni, si]):
                val = heatmap[ni, si]
                ax.text(si + 1, ni + 1, f"{val:.2f}", ha="center", va="center",
                        fontsize=8.5, fontweight="bold", family="Times New Roman",
                        color="white" if abs(val - 0.5) > 0.3 else "black")

    xs = np.arange(1, n_s + 1)
    ys = np.arange(1, n_n + 1)

    ax.set_xlim(0.5, n_s + 0.5)
    ax.set_ylim(0.5, n_n + 0.5)
    ax.set_xticks(xs)
    ax.set_yticks(ys)
    ax.set_xticklabels([f"Q{i}" for i in xs], fontsize=9, fontweight="bold")
    ax.set_yticklabels([f"Q{i}" for i in ys], fontsize=9, fontweight="bold")
    
    # Axis labels fontsize: 10 → 11
    ax.set_xlabel("Match Score Quantile", fontsize=12, fontweight="bold")
    ax.set_ylabel("SNR Quantile", fontsize=12, fontweight="bold")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    cbar = fig.colorbar(im, cax=ax_cb)
    cbar.set_label("Top-1 Accuracy", fontsize=10, fontweight="bold")
    cbar.ax.tick_params(labelsize=9)

    label_panel(ax, "C")
    return fig


# =============================================================================
# 7. Panel D – ROC Curve (Standalone, with inset table)
# =============================================================================

# 3 条 ROC 曲线的预测变量与配色（顺序 = 图例顺序）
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


def panel_d_roc(long_df, methods):
    """ROC Curve (Standalone): Score vs SNR vs Score+SNR."""
    fig, ax_roc = plt.subplots(figsize=(5.7, 4.2))
    fig.subplots_adjust(left=0.10, right=0.95, bottom=0.12, top=0.90)

    sub = long_df[long_df["method"] == "entropy"].dropna(
        subset=["match_score", "snr_plot", "correct"]).copy()
    if len(sub) < 100:
        fig.tight_layout()
        return fig

    _draw_panel_d(ax_roc, sub, draw_table=True)
    label_panel(ax_roc, "E")
    return fig


# =============================================================================
# 8. Panel E – Scatter with LOESS (Legend moved up, font size increased)
# =============================================================================

def panel_e_scatter(long_df, methods):
    """LOESS trend line + bootstrap CI: Top1 Similarity across SNR, rank > 1 only."""
    fig, ax = plt.subplots(figsize=(5.7, 4.0))

    sub = long_df[long_df["rank"] > 1].dropna(subset=["snr_plot", "similarity"]).copy()
    if sub.empty:
        fig.tight_layout()
        return fig

    for m in METHODS_ORDER:
        if m not in methods:
            continue
        sub_m = sub[sub["method"] == m]
        if len(sub_m) < 40:
            continue
        c = PALETTE[m]

        rho_m, _ = stats.spearmanr(sub_m["snr_plot"], sub_m["similarity"])
        x_raw = sub_m["snr_plot"].values
        y_raw = sub_m["similarity"].values

        if len(x_raw) > 3000:
            idx_sub = np.random.RandomState(42).choice(len(x_raw), 3000, replace=False)
            x_fit, y_fit = x_raw[idx_sub], y_raw[idx_sub]
        else:
            x_fit, y_fit = x_raw, y_raw

        lw = lowess(y_fit, x_fit, frac=0.3, return_sorted=True)
        ax.plot(lw[:, 0], lw[:, 1], color=c, linewidth=2,
                label=f"{m.capitalize()} (ρ={rho_m:+.3f})")

        n_grid = 100
        x_grid = np.linspace(x_fit.min(), x_fit.max(), n_grid)
        n_boot = 200
        boot_curves = []
        rng = np.random.RandomState(42)
        for _ in range(n_boot):
            idx_b = rng.choice(len(x_fit), len(x_fit), replace=True)
            lw_b = lowess(y_fit[idx_b], x_fit[idx_b], frac=0.3, return_sorted=True)
            boot_curves.append(np.interp(x_grid, lw_b[:, 0], lw_b[:, 1]))
        boot_curves = np.array(boot_curves)
        ci_lo = np.percentile(boot_curves, 2.5, axis=0)
        ci_hi = np.percentile(boot_curves, 97.5, axis=0)
        ax.fill_between(x_grid, ci_lo, ci_hi, color=c, alpha=0.10)

    # Axis labels fontsize: 10 → 12
    ax.set_xlabel("log10(1 + SNR)", fontsize=13, fontweight="bold")
    ax.set_ylabel("Top-1 Similarity", fontsize=13, fontweight="bold")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    
    ax.legend(loc="upper left", bbox_to_anchor=(0.02, 1.04), ncol=1, fontsize=10.0, frameon=True,
               facecolor="white", edgecolor="#cccccc", framealpha=0.85)
    label_panel(ax, "H")

    return fig


# =============================================================================
# 9. Statistics
# =============================================================================

def compute_statistics(long_df, methods):
    """Compute and save Statistics.csv."""
    stats_rows = []
    for m in METHODS_ORDER:
        if m not in methods:
            continue
        sub = long_df[long_df["method"] == m].dropna(subset=["rank_plot"])
        if sub.empty:
            continue

        r_score, _ = stats.spearmanr(sub["match_score"], sub["rank_neg"])
        sub_snr = sub.dropna(subset=["snr_plot"])
        r_snr = np.nan
        if len(sub_snr) > 1:
            r_snr, _ = stats.spearmanr(sub_snr["snr_plot"], sub_snr["rank_neg"])

        top1_acc = sub["correct"].mean()
        mean_rank = sub["rank"].mean()
        median_rank = sub["rank"].median()

        high = sub[sub["snr_group"] == "High"]
        low  = sub[sub["snr_group"] == "Low"]
        r_high = np.nan
        r_low  = np.nan
        if len(high) > 2:
            r_high, _ = stats.spearmanr(high["match_score"], high["rank_neg"])
        if len(low) > 2:
            r_low, _  = stats.spearmanr(low["match_score"], low["rank_neg"])

        acc_high = high["correct"].mean() if len(high) > 0 else np.nan
        acc_low  = low["correct"].mean()  if len(low) > 0 else np.nan

        snr_groups = []
        for q in sorted(sub["snr_quantile"].dropna().unique()):
            group_vals = sub[sub["snr_quantile"] == q]["rank_plot"].dropna().values
            if len(group_vals) > 0:
                snr_groups.append(group_vals)
        if len(snr_groups) >= 2:
            h_stat, p_val = kruskal(*snr_groups)
        else:
            h_stat, p_val = np.nan, np.nan

        stats_rows.append({
            "Method":                     m.capitalize(),
            "Spearman(score,-rank)_ALL":  round(r_score, 4),
            "Spearman(score,-rank)_High": round(r_high, 4) if not np.isnan(r_high) else "",
            "Spearman(score,-rank)_Low":  round(r_low, 4)  if not np.isnan(r_low)  else "",
            "Spearman(SNR,-rank)":        round(r_snr, 4)  if not np.isnan(r_snr) else "",
            "Top1 Accuracy":              round(top1_acc, 4),
            "Accuracy_highSNR":           round(acc_high, 4) if not np.isnan(acc_high) else "",
            "Accuracy_lowSNR":            round(acc_low, 4)  if not np.isnan(acc_low)  else "",
            "Mean Rank":                  round(mean_rank, 2),
            "Median Rank":                round(median_rank, 2),
            "Kruskal H":                  round(h_stat, 2) if not np.isnan(h_stat) else "",
            "P value":                    f"{p_val:.4e}" if not (isinstance(p_val, float) and np.isnan(p_val)) else "",
        })

    stats_df = pd.DataFrame(stats_rows)
    stats_path = os.path.join(OUT_DIR, "Statistics.csv")
    stats_df.to_csv(stats_path, index=False)
    print(f"\nStatistics saved to {stats_path}")
    print(stats_df.to_string(index=False))
    return stats_df


# =============================================================================
# 10. Export individual panels
# =============================================================================

def save_panel(fig, name):
    """Helper to save a panel figure cleanly as SVG and high-resolution TIF."""
    for ext in ["svg", "tif"]:
        fpath = os.path.join(OUT_DIR, f"Panel{name}.{ext}")
        try:
            fig.savefig(fpath, dpi=DPI)
            print(f"  Panel {name} saved as {ext.upper()}.")
        except PermissionError:
            print(f"  Panel {name}: permission denied (file locked for {ext}), skipping.")
        except Exception as e:
            print(f"  Panel {name}: failed to save as {ext.upper()} due to {e}")


def export_individual_panels(long_df, methods):
    """Export each individual panel (A-H, 按出现顺序) as separate SVG and TIF."""
    panels = {}
    ex1, ex2 = _load_examples()

    def do(name, fig):
        panels[name] = fig
        save_panel(fig, name)
        plt.close(fig)

    do("A", panel_a_individual(long_df, methods))
    do("B", panel_b_stratified(long_df, methods))
    do("C", panel_c_heatmap(long_df, methods))
    do("D", panel_f_curves(long_df))
    do("E", panel_d_roc(long_df, methods))
    if ex1 is not None:
        do("F", panel_example(ex1, "F"))
        do("G", panel_example(ex2, "G"))
    do("H", panel_e_scatter(long_df, methods))

    return panels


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
# 10.5 示例面板（Panel F/G）：EM 高置信但错 vs EM 低置信但 SNR 高且对
# =============================================================================

EXAMPLES_NPZ = os.path.join(os.path.dirname(__file__), "..", "analysis",
                            "MassSpecGym_Matching", "examples_5Da.npz")


def _load_examples():
    """载入两个示例（prepare_examples.py 导出）；缺文件返回 None。"""
    if not os.path.exists(EXAMPLES_NPZ):
        print(f"  WARNING: {EXAMPLES_NPZ} not found — example panels skipped.")
        return None, None
    z = np.load(EXAMPLES_NPZ, allow_pickle=True)

    def ex(p):
        structs = [{"smiles": str(sm), "sik": str(sk), "rank": int(rk),
                    "rank_end": int(re_), "role": str(rl)}
                   for sm, sk, rk, re_, rl in
                   zip(z[f"{p}_s_smiles"], z[f"{p}_s_sik"], z[f"{p}_s_rank"],
                       z[f"{p}_s_rank_end"], z[f"{p}_s_role"])]
        return {
            "fid": str(z[f"{p}_fid"][0]),
            "pmz": float(z[f"{p}_pmz"][0]),
            "adduct": str(z[f"{p}_adduct"][0]),
            "q_mz": z[f"{p}_q_mz"], "q_int": z[f"{p}_q_int"],
            "t_mz": z[f"{p}_t_mz"], "t_int": z[f"{p}_t_int"],
            "matched": z[f"{p}_matched"], "top15": z[f"{p}_top15"],
            "decoy": z[f"{p}_decoy"],
            "snr": float(z[f"{p}_snr"][0]),
            "em_p": float(z[f"{p}_em_p"][0]),
            "rank": int(z[f"{p}_rank"][0]),
            "margin": float(z[f"{p}_margin"][0]),
            "top1": float(z[f"{p}_top1"][0]),
            "structs": structs,
        }

    null = {"shape": float(z["null_shape"][0]),
            "scale": float(z["null_scale"][0]),
            "shift": float(z["null_shift"][0])}
    e1, e2 = ex("ex1"), ex("ex2")
    for e in (e1, e2):
        e["null"] = null
    return e1, e2


def _render_mol(smiles, size=(300, 220)):
    """RDKit 渲染 SMILES → RGB numpy 数组（失败返回 None）。"""
    try:
        from rdkit import Chem
        from rdkit.Chem.Draw import rdMolDraw2D
        from PIL import Image
        import io
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        d = rdMolDraw2D.MolDraw2DCairo(size[0], size[1])
        rdMolDraw2D.PrepareAndDrawMolecule(d, mol)
        d.FinishDrawing()
        img = Image.open(io.BytesIO(d.GetDrawingText()))
        return np.array(img.convert("RGB"))
    except Exception:
        return None


def _draw_em_null(ax, ex):
    """EM null 尾部可视化（替代 decoy 直方图——decoy 可能几乎不匹配，
    无法展示 EM 判定的依据）：
      曲线 p(s) = P(null ≥ s)（全局拟合 null 的尾部概率，log-y），
      top-1 分数竖线 + 尾部阴影（= p-value），decoy 分数 rug 沿底轴。
    F 中 decoy rug 靠近 top-1 → 尾部极小 → EM 判高置信；
    G 中 decoy rug 集中在 0、top-1 位于 ~5% 尾部 → EM 判不显著。"""
    from scipy.stats import gamma
    n = ex["null"]
    shape, scale, shift = n["shape"], n["scale"], n["shift"]
    borders = 1e-4
    s_grid = np.linspace(0.0, 1.0, 400)
    maxb = 1.0 + shift + borders          # 分数上界近似（分数 ≤ 1）
    cdf_maxb = gamma.cdf(maxb, a=shape, scale=scale)
    p_s = (cdf_maxb - gamma.cdf(s_grid + shift, a=shape, scale=scale)) / cdf_maxb

    top1 = ex["top1"]
    p_top1 = ex["em_p"]
    ax.plot(s_grid, p_s, color="#ff7f0e", linewidth=2)
    tail = s_grid >= top1
    ax.fill_between(s_grid[tail], 1e-8, p_s[tail], color="#ff7f0e", alpha=0.25)
    ax.axvline(top1, color="#d62728", linewidth=0.9, linestyle="--")
    # p 标注：位于 top-1 右侧、曲线之上的空白处（不与曲线/线重叠）
    ax.text(top1 + 0.012, min(1.0, p_top1 * 5),
            f"p = {ex['em_p']:.2e}", fontsize=8.5, fontweight="bold",
            color="#d62728", va="bottom")

    ax.set_xlim(0, 1)
    ax.set_ylim(1e-7, 1.1)
    ax.set_yscale("log")
    ax.set_xlabel("Entropy score", fontsize=9, fontweight="bold")
    ax.set_ylabel("P(null \u2265 score)", fontsize=9, fontweight="bold")
    ax.tick_params(labelsize=8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def _draw_example(fig, gs_ex, ex, letter):
    """单个示例面板：镜像谱（上，无文字）+ 候选分数 + EM null 尾部（中）+
    结构图对比（下）。"""

    ax_spec = fig.add_subplot(gs_ex[0, :])
    ax_sc = fig.add_subplot(gs_ex[1, 0:2])
    ax_dec = fig.add_subplot(gs_ex[1, 2])
    _draw_em_null(ax_dec, ex)

    # ── 1) 镜像谱：query 向上，top-1 候选向下，匹配峰连线（无文字）──
    qm, qi = ex["q_mz"], ex["q_int"]
    tm, ti = ex["t_mz"], ex["t_int"]
    qi_n = qi / np.max(qi)
    ti_n = ti / np.max(ti)
    m = ex["matched"]
    ax_spec.vlines(qm, 0, qi_n, color="#1f77b4", lw=1.2, zorder=2)
    ax_spec.vlines(tm, 0, -ti_n, color="#d62728", lw=1.2, zorder=2)
    for row in m:
        ax_spec.plot([row[0], row[0]],
                     [row[1] / np.max(qi), -row[2] / np.max(ti)],
                     color="#555555", lw=0.7, alpha=0.45, zorder=1)
    ax_spec.axhline(0, color="black", lw=0.9)
    ax_spec.set_xlim(0, max(qm.max(), tm.max()) + 3)
    ax_spec.set_ylim(-1.18, 1.18)
    ax_spec.set_yticks([])
    ax_spec.set_xlabel("m/z", fontsize=9, fontweight="bold")
    ax_spec.spines["top"].set_visible(False)
    ax_spec.spines["right"].set_visible(False)

    # ── 2) 候选分数（top-15）+ EM null 尾部 ──
    top = ex["top15"]
    xs = np.arange(1, len(top) + 1)
    for x, (sc, is_t, is_c) in zip(xs, top):
        ax_sc.scatter(x, sc, s=100 if is_t else 45,
                      color="#d62728" if is_t else ("#2ca02c" if is_c else "#9e9e9e"),
                      marker="*" if is_t else "o", zorder=3)
    ax_sc.axhline(ex["top1"], color="#d62728", lw=0.8, ls="--", alpha=0.5)
    ax_sc.set_xlim(0.5, len(xs) + 0.5)
    ax_sc.set_ylim(0, 1.02)
    ax_sc.set_xlabel("Candidate rank", fontsize=9, fontweight="bold")
    ax_sc.set_ylabel("Entropy score", fontsize=9, fontweight="bold")
    ax_sc.set_xticks(xs[::3])
    ax_sc.tick_params(labelsize=8)
    # SNR/margin：置于右上空白区（两示例该区域均无数据点）
    ax_sc.text(0.98, 0.90, f"SNR = {ex['snr']:.1f}    margin = {ex['margin']:.3f}",
               transform=ax_sc.transAxes, fontsize=8.5, fontweight="bold",
               ha="right", va="top")
    ax_sc.scatter([], [], s=70, color="#d62728", marker="*", label="top-1")
    ax_sc.scatter([], [], s=45, color="#2ca02c", marker="o",
                  label="correct structure")
    ax_sc.scatter([], [], s=45, color="#9e9e9e", marker="o", label="others")
    ax_sc.legend(loc="lower left", fontsize=7, frameon=False,
                 borderaxespad=0.1, handletextpad=0.3)
    ax_sc.spines["top"].set_visible(False)
    ax_sc.spines["right"].set_visible(False)

    # ── 3) 结构图对比：top-1 / correct / 其他候选（含连续名次区间）──
    structs = ex.get("structs") or []
    structs = sorted(structs,
                     key=lambda s: {"top1": 0, "correct": 1, "other": 2}[s["role"]])
    for j, m_ in enumerate(structs[:3]):
        ax_m = fig.add_subplot(gs_ex[2, j])
        ax_m.axis("off")
        img = _render_mol(m_["smiles"])
        if img is not None:
            ax_m.imshow(img)
        rng_s = f"rank {m_['rank']}" + \
            (f"-{m_['rank_end']}" if m_.get("rank_end", m_["rank"]) > m_["rank"] else "")
        if m_["role"] == "correct":
            col = "#2ca02c"
            cap = f"{rng_s} · correct"
        elif m_["role"] == "top1":
            col = "#2ca02c"
            cap = f"{rng_s} · top-1"
        else:
            col = "#555555"
            cap = f"{rng_s}"
        ax_m.set_title(cap, fontsize=8.5, color=col, fontweight="bold", pad=2)
        ax_m.text(0.5, -0.10, m_["sik"][:14], transform=ax_m.transAxes,
                  fontsize=6.5, ha="center", color="#777777")
        for sp in ax_m.spines.values():
            sp.set_color(col)
            sp.set_linewidth(1.2)

    label_panel(ax_spec, letter)


def panel_example(ex, letter):
    """单个示例的独立面板（Panel F / G）。"""
    fig = plt.figure(figsize=(5.7, 5.8))
    gs_ex = GridSpec(3, 3, figure=fig, height_ratios=[1.05, 0.95, 0.80],
                     width_ratios=[1.3, 0.9, 1.0], hspace=0.38, wspace=0.18,
                     left=0.08, right=0.97, bottom=0.10, top=0.90)
    _draw_example(fig, gs_ex, ex, letter)
    return fig


# =============================================================================
# 11. Stitched figure – main output
# =============================================================================

def render_stitched(long_df, methods):
    """Render all 5 panels directly onto one figure (v3 布局：
    Row1 A|C, Row2 B(双版)|D, Row3 E 整行)。"""
    fig = plt.figure(figsize=(FIG_WIDTH, FIG_HEIGHT), facecolor="white")

    gs = GridSpec(3, 3, figure=fig,
                  left=0.04, right=0.99, bottom=0.05, top=0.92,
                  hspace=0.32, wspace=0.22, height_ratios=[1.0, 1.0, 1.3])

    # =========================================================================
    # Row 1, Cols 0-1: Panel A – Accuracy vs Quantile + Calibration insets
    # =========================================================================
    gsA = gs[0, 0:2].subgridspec(1, 2, wspace=0.30)
    axA_left  = fig.add_subplot(gsA[0, 0])
    axA_right = fig.add_subplot(gsA[0, 1])

    all_sub = long_df.dropna(subset=["correct", "match_score", "snr"])

    # --- Left: Match Score Quantile vs Accuracy ---
    for m in METHODS_ORDER:
        if m not in methods:
            continue
        sub = all_sub[all_sub["method"] == m].dropna(subset=["score_quantile"])
        if len(sub) < 40:
            continue
        c = PALETTE[m]
        quants = sorted(sub["score_quantile"].unique())
        accs, cl, ch = [], [], []
        for q in quants:
            sq = sub[sub["score_quantile"] == q]
            vals = sq["correct"].values
            acc = vals.mean()
            accs.append(acc * 100)
            if len(vals) > 1:
                boot = np.random.choice(vals, size=(500, len(vals)), replace=True)
                bm = boot.mean(axis=1)
                cl.append(np.percentile(bm, 2.5) * 100)
                ch.append(np.percentile(bm, 97.5) * 100)
            else:
                cl.append(acc * 100); ch.append(acc * 100)
        # Removed correlation coefficients from legend labels
        axA_left.plot(quants, accs, color=c, linewidth=2, label=f"{m.capitalize()}")
        axA_left.fill_between(quants, cl, ch, color=c, alpha=0.15)

    axA_left.set_xlabel("Score Quantile", fontsize=11, fontweight="bold")
    axA_left.set_ylabel("Accuracy (%)", fontsize=11, fontweight="bold")
    axA_left.spines["top"].set_visible(False)
    axA_left.spines["right"].set_visible(False)

    # Calibration inset (Score, entropy only)
    axA_insL = inset_axes(axA_left, width="100%", height="100%",
                          bbox_to_anchor=(0.58, 0.18, 0.38, 0.35),
                          bbox_transform=axA_left.transAxes,
                          borderpad=0)
    _draw_calibration(axA_insL, all_sub[(all_sub["method"] == "entropy")].dropna(subset=["score_quantile"]),
                      "score_quantile", "match_score", "Normalized Score",
                      title="Calibration (entropy)")

    # --- Right: SNR Quantile vs Accuracy ---
    for m in METHODS_ORDER:
        if m not in methods:
            continue
        sub = all_sub[all_sub["method"] == m].dropna(subset=["snr_quantile"])
        if len(sub) < 40:
            continue
        c = PALETTE[m]
        quants = sorted(sub["snr_quantile"].unique())
        accs, cl, ch = [], [], []
        for q in quants:
            sq = sub[sub["snr_quantile"] == q]
            vals = sq["correct"].values
            acc = vals.mean()
            accs.append(acc * 100)
            if len(vals) > 1:
                boot = np.random.choice(vals, size=(500, len(vals)), replace=True)
                bm = boot.mean(axis=1)
                cl.append(np.percentile(bm, 2.5) * 100)
                ch.append(np.percentile(bm, 97.5) * 100)
            else:
                cl.append(acc * 100); ch.append(acc * 100)
        # Removed correlation coefficients from legend labels
        axA_right.plot(quants, accs, color=c, linewidth=2, label=f"{m.capitalize()}")
        axA_right.fill_between(quants, cl, ch, color=c, alpha=0.15)

    axA_right.set_xlabel("SNR Quantile", fontsize=11, fontweight="bold")
    axA_right.set_ylabel("Accuracy (%)", fontsize=11, fontweight="bold")
    axA_right.spines["top"].set_visible(False)
    axA_right.spines["right"].set_visible(False)

    # Shared legend shifted UPWARDS to avoid overlapping with high peak curves
    handles, labels = axA_left.get_legend_handles_labels()
    axA_left.legend(handles, labels, loc="lower center", bbox_to_anchor=(1.15, 1.03),
                    ncol=len(handles), fontsize=8, frameon=True,
                    facecolor="white", edgecolor="#cccccc", framealpha=0.85)

    # Calibration inset (SNR, entropy only)
    axA_insR = inset_axes(axA_right, width="100%", height="100%",
                          bbox_to_anchor=(0.58, 0.18, 0.38, 0.35),
                          bbox_transform=axA_right.transAxes,
                          borderpad=0)
    _draw_calibration(axA_insR, all_sub[(all_sub["method"] == "entropy")].dropna(subset=["snr_quantile", "snr_plot"]),
                      "snr_quantile", "snr", "Normalized log10(1+SNR)", x_col="snr_plot",
                      title="Calibration (entropy)")

    label_panel(axA_left, "A", x=-0.15, y=1.12)

    # =========================================================================
    # =========================================================================
    # Row 2, Col 0: Panel C – Heatmap（B/C 互换后至此处）
    # =========================================================================
    gsC = gs[1, 0].subgridspec(1, 2, width_ratios=[18, 1], wspace=0.08)
    axC = fig.add_subplot(gsC[0])
    axC_cb = fig.add_subplot(gsC[1])
    sub_c = long_df.dropna(subset=["snr", "correct"]).copy()

    if not sub_c.empty:
        try:
            sub_c["score_q10"] = pd.qcut(sub_c["match_score"], 10, labels=False, duplicates="drop")
            sub_c["snr_q10"]   = pd.qcut(sub_c["snr"], 10, labels=False, duplicates="drop")
            score_bins = sorted(sub_c["score_q10"].dropna().unique())
            snr_bins   = sorted(sub_c["snr_q10"].dropna().unique())
            n_s, n_n = len(score_bins), len(snr_bins)

            heatmap = np.full((n_n, n_s), np.nan)
            for si, sb in enumerate(score_bins):
                for ni, nb in enumerate(snr_bins):
                    mask = (sub_c["score_q10"] == sb) & (sub_c["snr_q10"] == nb)
                    if mask.sum() > 0:
                        heatmap[ni, si] = sub_c.loc[mask, "correct"].mean()

            im = axC.imshow(
                np.ma.masked_invalid(heatmap),
                origin="lower", aspect="auto",
                extent=(0.5, n_s + 0.5, 0.5, n_n + 0.5),
                cmap="RdBu", vmin=0, vmax=1, interpolation="nearest",
            )

            # Cell annotations
            for si in range(n_s):
                for ni in range(n_n):
                    if not np.isnan(heatmap[ni, si]):
                        val = heatmap[ni, si]
                        axC.text(si + 1, ni + 1, f"{val:.2f}", ha="center", va="center",
                                 fontsize=8.5, fontweight="bold", family="Times New Roman",
                                 color="white" if abs(val - 0.5) > 0.3 else "black")

            xs = np.arange(1, n_s + 1)
            ys = np.arange(1, n_n + 1)

            axC.set_xlim(0.5, n_s + 0.5)
            axC.set_ylim(0.5, n_n + 0.5)
            axC.set_xticks(xs)
            axC.set_yticks(ys)
            axC.set_xticklabels([f"Q{i}" for i in xs], fontsize=9, fontweight="bold")
            axC.set_yticklabels([f"Q{i}" for i in ys], fontsize=9, fontweight="bold")

            # Colorbar on dedicated axis
            cbar = fig.colorbar(im, cax=axC_cb)
            cbar.set_label("Top-1 Accuracy", fontsize=10, fontweight="bold")
            cbar.ax.tick_params(labelsize=9)

        except Exception as e:
            print(f"Panel C warning: {e}")
            pass

    # Axis labels fontsize: 10 → 11
    axC.set_xlabel("Match Score Quantile", fontsize=12, fontweight="bold")
    axC.set_ylabel("SNR Quantile", fontsize=12, fontweight="bold")
    axC.spines["top"].set_visible(False)
    axC.spines["right"].set_visible(False)
    label_panel(axC, "C")

    # =========================================================================
    # Row 1, Col 2: Panel B – 原版 SNR 分层（B/C 互换后至此处）
    # =========================================================================
    gsB = gs[0, 2].subgridspec(2, 1, height_ratios=[2.7, 1.0], hspace=0.32)
    axB = fig.add_subplot(gsB[0])
    axB_tbl = fig.add_subplot(gsB[1])
    axB_tbl.axis("off")
    _b_side_snr(axB, axB_tbl, long_df)
    label_panel(axB, "B")

    # =========================================================================
    # Row 2, Col 1: Panel D – SNR vs Passatutto EM p 累积精度曲线
    # =========================================================================
    axD = fig.add_subplot(gs[1, 1])
    _draw_panel_f(axD, long_df)
    label_panel(axD, "D")

    # =========================================================================
    # Row 2, Col 2: Panel E – ROC Curve（Score / SNR / Score+SNR）
    # =========================================================================
    axE = fig.add_subplot(gs[1, 2])
    sub_d = long_df[long_df["method"] == "entropy"].dropna(
        subset=["match_score", "snr_plot", "correct"]).copy()

    _draw_panel_d(axE, sub_d, draw_table=True)
    label_panel(axE, "E")

    # =========================================================================
    # Row 3, Cols 0-1: Panel F / G – 两个示例（EM 高置信但错 | EM 低置信但 SNR 高且对）
    # =========================================================================
    ex1, ex2 = _load_examples()
    if ex1 is not None:
        gsF = gs[2, 0].subgridspec(3, 3, height_ratios=[1.05, 0.95, 0.80],
                                   width_ratios=[1.3, 0.9, 1.0], hspace=0.38,
                                   wspace=0.18)
        _draw_example(fig, gsF, ex1, "F")
        gsG = gs[2, 1].subgridspec(3, 3, height_ratios=[1.05, 0.95, 0.80],
                                   width_ratios=[1.3, 0.9, 1.0], hspace=0.38,
                                   wspace=0.18)
        _draw_example(fig, gsG, ex2, "G")
    else:
        print("  WARNING: examples_5Da.npz missing — Panel F/G skipped.")

    # =========================================================================
    # Row 3, Col 2: Panel H – Similarity vs SNR
    # =========================================================================
    axH = fig.add_subplot(gs[2, 2])
    sub_e = long_df[long_df["rank"] > 1].dropna(subset=["snr_plot", "similarity"]).copy()

    if not sub_e.empty:
        for m in METHODS_ORDER:
            if m not in methods:
                continue
            sub_m = sub_e[sub_e["method"] == m]
            if len(sub_m) < 40:
                continue
            c = PALETTE[m]
            rho_m, _ = stats.spearmanr(sub_m["snr_plot"], sub_m["similarity"])

            x_raw = sub_m["snr_plot"].values
            y_raw = sub_m["similarity"].values

            if len(x_raw) > 3000:
                idx_sub = np.random.RandomState(42).choice(len(x_raw), 3000, replace=False)
                x_fit, y_fit = x_raw[idx_sub], y_raw[idx_sub]
            else:
                x_fit, y_fit = x_raw, y_raw

            lw = lowess(y_fit, x_fit, frac=0.3, return_sorted=True)
            axH.plot(lw[:, 0], lw[:, 1], color=c, linewidth=2,
                     label=f"{m.capitalize()} (ρ={rho_m:+.3f})")

            n_grid = 100
            x_grid = np.linspace(x_fit.min(), x_fit.max(), n_grid)
            n_boot = 200
            boot_curves = []
            rng = np.random.RandomState(42)
            for _ in range(n_boot):
                idx_b = rng.choice(len(x_fit), len(x_fit), replace=True)
                lw_b = lowess(y_fit[idx_b], x_fit[idx_b], frac=0.3, return_sorted=True)
                boot_curves.append(np.interp(x_grid, lw_b[:, 0], lw_b[:, 1]))
            boot_curves = np.array(boot_curves)
            ci_lo = np.percentile(boot_curves, 2.5, axis=0)
            ci_hi = np.percentile(boot_curves, 97.5, axis=0)
            axH.fill_between(x_grid, ci_lo, ci_hi, color=c, alpha=0.10)

    # Axis labels fontsize: 10 → 12
    axH.set_xlabel("log10(1 + SNR)", fontsize=13, fontweight="bold")
    axH.set_ylabel("Top-1 Similarity", fontsize=13, fontweight="bold")
    axH.spines["top"].set_visible(False)
    axH.spines["right"].set_visible(False)
    
    axH.legend(loc="upper left", bbox_to_anchor=(0.02, 1.04), ncol=1, fontsize=10.0, frameon=True,
               facecolor="white", edgecolor="#cccccc", framealpha=0.85)
    label_panel(axH, "H")

    return fig


# =============================================================================
# MAIN
# =============================================================================

def main():
    print("=" * 70)
    print("MassSNR Figure Pipeline v2 — 5 Da Benchmark (Styling Updated)")
    print("=" * 70)

    # 1. Read data
    print("\n[1/6] Reading data...")
    long_df, methods = read_and_reshape(CSV_PATH)
    print(f"  {len(long_df)} records, {len(methods)} methods")
    print(f"  Overall Top-1 Accuracy: {long_df['correct'].mean():.4f}")
    high_n = (long_df["snr_group"] == "High").sum()
    low_n  = (long_df["snr_group"] == "Low").sum()
    print(f"  High SNR (≥{SNR_THRESHOLD}): {high_n}  |  Low SNR (<{SNR_THRESHOLD}): {low_n}")

    # Save processed data
    processed_path = os.path.join(OUT_DIR, "processed_data.csv")
    long_df.to_csv(processed_path, index=False)
    print(f"  Processed data saved to {processed_path}")

    # 2. Statistics
    print("\n[2/6] Computing statistics...")
    stats_df = compute_statistics(long_df, methods)

    # 3. Individual panels
    print("\n[3/6] Generating and exporting individual panels...")
    panels = export_individual_panels(long_df, methods)

    # 4. Stitched figure
    print("\n[4/6] Stitching final figure...")
    fig_final = render_stitched(long_df, methods)

    # 5. Export Stitched Figure in multiple formats including TIF
    print("\n[5/6] Exporting stitched final figure...")
    for fmt, fname in [("PDF", "Figure_Final.pdf"), ("SVG", "Figure_Final.svg"),
                        ("PNG", "Figure_Final.png"), ("TIF", "Figure_Final.tif")]:
        fpath = os.path.join(OUT_DIR, fname)
        try:
            fig_final.savefig(fpath, dpi=DPI)
            print(f"  {fmt}: {fpath}")
        except PermissionError:
            print(f"  {fmt}: permission denied (file locked), skipping.")

    # 6. Done
    print("\n[6/6] Done!")
    print(f"\nAll outputs (both individual panels and final stitched figures in SVG and TIF) in: {OUT_DIR}")
    print("=" * 70)


if __name__ == "__main__":
    main()
