#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
CASMI 三工具 (DeepMass / MetFrag / SIRIUS) SNR 多面板图。
CASMI 分析逻辑参照 "D:\\MassSNR v0\\scripts\\figure_casmi_snr_2.py"。

Panels:
  A – 百分位散点分类图（每方法一子图, v0 figure_casmi_snr_2 逻辑）:
      X = Score 百分位 (0–100), Y = SpecSNR 百分位 (0–100)
      Correct 蓝 / Incorrect 红 散点, 灰色十分位网格
      Logistic 回归 decision boundary（黑色虚线）+ 文本框 y=mx+c / ACC / n
      底部/右侧 KDE 边缘分布（保留 v1 设定）
  B – 案例研究: Ambiguous vs Confident (DeepMass, 谱图 + 候选表)
  C – ROC 对比: Score Only (虚线) vs Score + SNR (实线) + ΔAUC 柱状图
  D – 小提琴图: x = True Annotation (Correct/Incorrect), y = SpecSNR 分布, 按方法分组

布局（约 3×3 等宽排布, 图宽 17.5 与 plot_massspecgym_figure_5Da 一致）:
  Row 0: Panel A (1×3 子图, 每列 = 1/3 图宽)
  Row 1: Panel B (2 列, 每列 = 1/3 图宽, B 总宽 = 2×C/D)
         | Panel C (右上) / Panel D (右下, 1 列 = 1/3 图宽)

输入: analysis/CASMI_InSilicon/casmi_tool_benchmark.csv
谱图: data/CASMI/all_casmi.mgf (COMPOUND_NAME=challenge_N, 峰表 mz int)

输出: analysis/CASMI_InSilicon/figure_output/
"""
from __future__ import annotations

import os
import warnings
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, roc_curve

warnings.filterwarnings("ignore")

# =============================================================================
# 0. Configuration
# =============================================================================

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CSV_PATH = os.path.join(BASE_DIR, "analysis", "CASMI_InSilicon",
                        "casmi_tool_benchmark.csv")
MGF_PATH = os.path.join(BASE_DIR, "data", "CASMI", "all_casmi.mgf")
DEEPMASS_DIR = os.path.join(BASE_DIR, "data", "CASMI", "converted", "deepmass_1")
OUT_DIR = os.path.join(BASE_DIR, "analysis", "CASMI_InSilicon", "figure_output")
DPI = 600
FIG_WIDTH = 17.5
FIG_HEIGHT = 15.5  # 与 v0 CASMI 图一致; 拼接图面板更大, 文字更清晰

# 拼接图 (compact) 的字号缩放系数: 0.92, 接近完整字号 (5Da 拼接图不缩放)
COMPACT_FS = 1.0  # 与 5Da 一致: 拼接图不缩小字号

os.makedirs(OUT_DIR, exist_ok=True)

METHODS = ["DeepMass", "MetFrag", "SIRIUS"]

PALETTE = {
    "DeepMass": "#ff7f0e",
    "MetFrag":  "#d62728",
    "SIRIUS":   "#8c564b",
}

LABELS = {
    "DeepMass": "DeepMass 2.0",
    "MetFrag":  "MetFrag 2.5",
    "SIRIUS":   "SIRIUS 5.8",
}

# 每方法的 top-1 得分列（三工具统一为 Structure Score）
SCORE_COLS = {
    "DeepMass": "DeepMass_top1_structure_score",
    "MetFrag":  "MetFrag_top1_structure_score",
    "SIRIUS":   "SIRIUS_top1_structure_score",
}

# Panel D 颜色语义：Correct 红 / Incorrect 蓝（Panel A 用 v0 语义: Correct 蓝 / Incorrect 红）
POS_COLOR = "#d62728"
NEG_COLOR = "#1f77b4"

SNR_LOG_MAX = np.log10(1 + 1000.0)  # SNR 上限 1000 → log10(1001) ≈ 3.0


# =============================================================================
# 1. Global style
# =============================================================================

def set_style():
    """全局样式与 plot_massspecgym_figure_5Da.py 一致：Times New Roman 加粗"""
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


def _significance_stars(p_val: float) -> str:
    """Convert p-value to significance star string."""
    if p_val < 0.0001:
        return "****"
    elif p_val < 0.001:
        return "***"
    elif p_val < 0.01:
        return "**"
    elif p_val < 0.05:
        return "*"
    return ""


def _draw_significance_bracket(ax, x1: float, x2: float, y: float, h: float,
                               p_val: float, fontsize: int = 9) -> None:
    """Draw a significance bracket with star annotation between two x positions."""
    stars = _significance_stars(p_val)
    if not stars:
        return
    ax.plot([x1, x1, x2, x2], [y, y + h, y + h, y], lw=0.7, color="black",
            clip_on=False)
    ax.text((x1 + x2) / 2, y + h, stars, ha="center", va="bottom",
            fontsize=fontsize, fontweight="bold")


# =============================================================================
# 2. 数据读取
# =============================================================================

def read_and_reshape(csv_path: str) -> pd.DataFrame:
    """benchmark CSV → 长表。列: method, match_score, rank, snr, correct,
    identifier, score_norm(0-1 winsorized min-max), score_pct, snr_pct,
    snr_plot(log)。"""
    df = pd.read_csv(csv_path)

    records = []
    for m in METHODS:
        rank_col = f"{m}_rank"
        snr_col = f"{m}_snr"
        sim_col = f"{m}_top1_similarity"
        for _, row in df.iterrows():
            if pd.isna(row[rank_col]) or str(row[rank_col]) == "":
                continue
            try:
                rank_v = int(row[rank_col])
                score_v = float(row[SCORE_COLS[m]])
                snr_v = float(row[snr_col]) if str(row[snr_col]) != "N/A" else np.nan
                sim_v = float(row[sim_col]) if row[sim_col] not in ("N/A", "") else np.nan
            except (ValueError, TypeError):
                continue
            records.append({
                "method":       m,
                "match_score":  score_v,
                "rank":         rank_v,
                "snr":          snr_v,
                "similarity":   sim_v,
                "correct":      int(rank_v == 1),
                "identifier":   row["identifier"],
            })

    long_df = pd.DataFrame(records)
    print(f"  Long records: {len(long_df)}")

    # SNR 绘图值: log10(1 + clip(SNR, 0, 1000))
    long_df["snr_plot"] = np.where(
        long_df["snr"].notna(),
        np.log10(1 + long_df["snr"].clip(lower=0, upper=1000)),
        np.nan,
    )

    # 每方法 winsorized min-max 归一化 Score → [0, 1]
    # （分数有极端离群值，先裁剪 1st/99.5th 百分位再 min-max）
    normed = []
    for m in METHODS:
        sub = long_df[long_df["method"] == m]
        lo, hi = sub["match_score"].quantile(0.01), sub["match_score"].quantile(0.995)
        clipped = sub["match_score"].clip(lower=lo, upper=hi)
        span = hi - lo
        normed.append((clipped - lo) / span if span > 0 else 0.5)
    long_df["score_norm"] = pd.concat(normed)

    # 每方法内 Score 百分位（Panel B 案例搜索用）
    long_df["score_pct"] = long_df.groupby("method")["match_score"].transform(
        lambda x: x.rank(pct=True) * 100
    )

    # 每方法内 SNR 百分位（Panel A 百分位散点用，v0 逻辑）
    long_df["snr_pct"] = long_df.groupby("method")["snr"].transform(
        lambda x: x.rank(pct=True) * 100
    )

    n_dropped = int(long_df["snr_plot"].isna().sum())
    if n_dropped > 0:
        print(f"  Note: {n_dropped} records with NaN SNR excluded from SNR plots")
    return long_df


# =============================================================================
# 3. 谱图解析（CASMI MGF）
# =============================================================================

def parse_mgf_spectra(filepath: str) -> Dict[str, dict]:
    """解析 CASMI MGF → {challenge_N: {peaks, formula, adduct, smiles,
    inchikey, precursor_mz}}。谱图以 BEGIN IONS / END IONS 界定，
    峰行为 "m/z 强度" 两列。"""
    spectra: Dict[str, dict] = {}
    cur_name, cur_meta, peaks = None, {}, []
    with open(filepath, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            s = line.strip()
            if s == "BEGIN IONS":
                cur_meta, peaks = {}, []
                cur_name = None
            elif s == "END IONS":
                if cur_name:
                    spectra[cur_name] = {**cur_meta, "peaks": peaks}
            elif "=" in s:
                key, _, val = s.partition("=")
                if key == "COMPOUND_NAME":
                    cur_name = val.strip()
                elif key in ("FORMULA", "ADDUCT", "SMILES", "INCHIKEY",
                             "PRECURSOR_MZ"):
                    cur_meta[key.lower()] = val.strip()
            else:
                parts = s.split()
                if len(parts) == 2:
                    try:
                        peaks.append((float(parts[0]), float(parts[1])))
                    except ValueError:
                        pass
    print(f"  Parsed {len(spectra)} spectra from CASMI MGF.")
    return spectra


# =============================================================================
# 4. Panel A – Hexbin 密度分类图（每方法一子图）
# =============================================================================

def _kde_curve(ax, values, color, rotated=False, linewidth=1.2):
    """在边缘条上绘制 KDE 密度曲线（带浅色填充）"""
    if len(values) < 3:
        return
    kde = stats.gaussian_kde(values)
    grid = np.linspace(values.min(), values.max(), 200)
    d = kde(grid)
    if rotated:
        ax.plot(d, grid, color=color, linewidth=linewidth, alpha=0.9)
        ax.fill_betweenx(grid, 0, d, color=color, alpha=0.15)
    else:
        ax.plot(grid, d, color=color, linewidth=linewidth, alpha=0.9)
        ax.fill_between(grid, 0, d, color=color, alpha=0.15)


def draw_panel_a(fig, gs, long_df, compact=False):
    """Panel A: 每方法百分位散点图（v0 figure_casmi_snr_2 逻辑）
      - X = Score 百分位 (0–100), Y = SpecSNR 百分位 (0–100)
      - Correct 蓝 #1f77b4 / Incorrect 红 #d62728 散点 + 灰色十分位网格
      - Logistic 回归决策边界（黑色虚线）+ 文本框 y=mx+c / ACC / n
      - 底部/右侧 KDE 边缘分布（保留 v1 设定）
    gs: 1×3 GridSpec（每方法一子图, 1 行）。"""
    fs = COMPACT_FS if compact else 1.0

    axes = []
    for idx, method in enumerate(METHODS):
        subgs = gs[idx].subgridspec(
            2, 2, height_ratios=[4.2, 1.0], width_ratios=[5.0, 1.0],
            hspace=0.05, wspace=0.05)
        ax = fig.add_subplot(subgs[0, 0])
        ax_right = fig.add_subplot(subgs[0, 1], sharey=ax)
        ax_bottom = fig.add_subplot(subgs[1, 0], sharex=ax)

        data = long_df[(long_df["method"] == method) &
                       long_df["score_pct"].notna() &
                       long_df["snr_pct"].notna()].copy()
        pos = data[data["correct"] == 1]
        neg = data[data["correct"] == 0]
        axes.append(ax)

        if data.empty:
            ax.text(0.5, 0.5, "No data", ha="center", va="center",
                    transform=ax.transAxes, fontsize=10)
            ax.set_title(LABELS[method], fontsize=11 * fs, fontweight="bold")
            continue

        ax.set_xlim(-2, 102)
        ax.set_ylim(-2, 102)
        ax.set_xticks(range(0, 101, 25))
        ax.set_yticks(range(0, 101, 25))

        # ---- 百分位散点（v0: Correct 蓝 / Incorrect 红） ----
        if len(pos) > 0:
            ax.scatter(pos["score_pct"], pos["snr_pct"],
                       c="#1f77b4", alpha=0.45, s=14 * fs, edgecolors="none",
                       label="Correct (rank=1)", zorder=3)
        if len(neg) > 0:
            ax.scatter(neg["score_pct"], neg["snr_pct"],
                       c="#d62728", alpha=0.40, s=14 * fs, edgecolors="none",
                       label="Incorrect (rank>1)", zorder=3)

        # 灰色十分位网格
        for d in range(10, 100, 10):
            ax.axvline(x=d, color="#cccccc", linewidth=0.4, linestyle="--", zorder=0)
            ax.axhline(y=d, color="#cccccc", linewidth=0.4, linestyle="--", zorder=0)

        # ---- Logistic 回归决策边界 + ACC/n 文本框（v0 逻辑） ----
        if len(data) >= 20 and data["correct"].nunique() == 2:
            try:
                X_sub = data[["score_pct", "snr_pct"]].values
                y_sub = data["correct"].values
                lr = LogisticRegression(solver="lbfgs", max_iter=5000, random_state=42)
                lr.fit(X_sub, y_sub)
                w1, w2 = lr.coef_[0]
                b = lr.intercept_[0]
                x_line = np.array([0, 100])
                y_line = -(b + w1 * x_line) / w2
                mask = (y_line >= 0) & (y_line <= 100)
                if mask.any():
                    ax.plot(x_line[mask], y_line[mask], "k--", linewidth=1.5 * fs,
                            alpha=0.75, zorder=4)

                acc = lr.score(X_sub, y_sub)
                m = -w1 / w2
                c_val = -b / w2
                eq_str = f"y = {m:.2f}x + {c_val:.2f}"
                ax.text(0.95, 0.04, f"{eq_str}\nACC = {acc:.3f}  n = {len(data)}",
                        transform=ax.transAxes, fontsize=9 * fs, fontweight="bold",
                        ha="right", va="bottom",
                        bbox=dict(boxstyle="round,pad=0.3", facecolor="white",
                                  alpha=0.85, edgecolor="#cccccc"))
            except Exception:
                pass

        # ---- 边缘分布（保留 v1 设定: 底部 = Score 百分位, 右侧 = SNR 百分位） ----
        for axs, values, rotated in ((ax_bottom, "score_pct", False),
                                     (ax_right, "snr_pct", True)):
            for lbl, color in (("pos", "#1f77b4"), ("neg", "#d62728")):
                vals = pos[values] if lbl == "pos" else neg[values]
                if len(vals) > 3:
                    _kde_curve(axs, vals, color, rotated=rotated,
                               linewidth=1.0 * fs)

        ax_bottom.set_xlim(-2, 102)
        ax_right.set_ylim(-2, 102)
        ax_bottom.set_ylim(0, None)
        ax_right.set_xlim(0, None)
        ax_bottom.tick_params(labelsize=9 * fs)
        ax_right.tick_params(labelsize=9 * fs)
        ax_bottom.set_xlabel("Score Percentile", fontsize=9 * fs)
        ax_right.set_ylabel("SNR Percentile", fontsize=9 * fs)
        for axs in (ax_bottom, ax_right):
            axs.spines["top"].set_visible(False)
            axs.spines["right"].set_visible(False)
        ax_bottom.yaxis.set_visible(False)
        ax_right.xaxis.set_visible(False)
        ax.tick_params(labelsize=8.5 * fs)
        ax.set_xlabel("Score Percentile (within method)", fontsize=10 * fs)
        ax.set_ylabel("SNR Percentile (within method)", fontsize=10 * fs)
        ax.set_title(LABELS[method], fontsize=11 * fs, fontweight="bold")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    return axes


def panel_a_figure(long_df):
    fig = plt.figure(figsize=(13.8, 5.6))
    gs = fig.add_gridspec(1, 3, left=0.07, right=0.985, bottom=0.16, top=0.86,
                          wspace=0.22)
    axes = draw_panel_a(fig, gs, long_df, compact=False)
    handles = [
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#1f77b4",
                   markersize=8, label="Correct (rank = 1)"),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#d62728",
                   markersize=8, label="Incorrect (rank > 1)"),
    ]
    # 图例置于子图区上方空白（gs top=0.86 之上），避免遮挡
    fig.legend(handles=handles, loc="upper center", ncol=2, fontsize=11,
               frameon=True, facecolor="white", edgecolor="#cccccc", framealpha=0.9,
               bbox_to_anchor=(0.5, 0.975))
    return fig


# =============================================================================
# 5. Panel B – 案例研究（DeepMass）
# =============================================================================

def _plot_spectrum(ax, peaks: List[Tuple[float, float]], color: str = "#333333",
                   linewidth: float = 0.6, alpha: float = 0.85):
    if not peaks:
        ax.text(0.5, 0.5, "No peaks", ha="center", va="center",
                transform=ax.transAxes)
        return
    mz_array = np.array([p[0] for p in peaks])
    int_array = np.array([p[1] for p in peaks])
    max_int = int_array.max()
    if max_int > 0:
        int_array = int_array / max_int
    for mz, inten in zip(mz_array, int_array):
        if inten > 0.001:
            ax.plot([mz, mz], [0, inten], color=color, linewidth=linewidth,
                    alpha=alpha)
    ax.axhline(y=0, color="black", linewidth=0.4)
    ax.set_xlabel("m/z", fontsize=13)
    ax.set_ylabel("Rel. Intensity", fontsize=13)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(labelsize=10)


def load_candidates(identifier: str, method_dir: str) -> List[dict]:
    """读取 DeepMass challenge 候选 CSV。
    列: (0) index, (1) Title, (2) MolecularFormula, (3) CanonicalSMILES,
        (4) InChIKey, (5) Database IDs, (6) Formula Score, (7) Structure Score,
        (8) Consensus Score"""
    import csv
    path = os.path.join(method_dir, f"{identifier}.csv")
    candidates = []
    if not os.path.exists(path):
        return candidates
    with open(path, "r", encoding="utf-8") as f:
        reader = csv.reader(f)
        next(reader, None)
        for row in reader:
            if len(row) < 8:
                continue
            smiles = row[3].strip() if len(row) > 3 else ""
            inchikey = row[4].strip() if len(row) > 4 else ""
            ss_str = row[7].strip() if len(row) > 7 else ""
            try:
                ss = float(ss_str) if ss_str else 0.0
            except ValueError:
                ss = 0.0
            candidates.append({"smiles": smiles, "inchikey": inchikey,
                               "structure_score": ss})
    return candidates


def _draw_candidate_table(ax, candidates: List[dict], correct_inchikey: str,
                          title: str, top_score_title: str, snr_value: float,
                          compact: bool = False):
    fs = COMPACT_FS if compact else 1.0
    ax.axis("off")
    ax.text(0.0, 1.02, title, transform=ax.transAxes, fontsize=12 * fs,
            fontweight="bold", va="bottom", ha="left")
    ax.text(0.0, 0.93, f"Top Structure Score = {top_score_title}",
            transform=ax.transAxes, fontsize=10 * fs, va="top", ha="left")
    ax.text(0.0, 0.87, f"SNR = {snr_value:.2f}", transform=ax.transAxes,
            fontsize=10 * fs, va="top", ha="left", fontweight="bold",
            color="#d62728" if snr_value < 2 else "#2ca02c")

    col_labels = ["Rank", "Structure Score", "SMILES"]
    n_rows = min(len(candidates), 8)
    table_bottom = 0.02
    table_top = 0.78
    row_height = (table_top - table_bottom) / (n_rows + 1)
    col_widths = [0.08, 0.20, 0.72]
    col_starts = [0.0]
    for w in col_widths[:-1]:
        col_starts.append(col_starts[-1] + w)

    for j, (label, cs) in enumerate(zip(col_labels, col_starts)):
        ax.text(cs + col_widths[j] / 2, table_top + row_height * 0.2,
                label, fontsize=8 * fs, fontweight="bold", ha="center",
                va="center", transform=ax.transAxes)
    ax.plot([0.0, 1.0], [table_top, table_top], color="black", linewidth=0.6,
            transform=ax.transAxes, clip_on=False)

    correct_prefix = correct_inchikey[:14].upper()
    for i in range(n_rows):
        cand = candidates[i]
        row_y = table_top - (i + 1) * row_height
        is_correct = cand["inchikey"][:14].upper() == correct_prefix
        row_color = "#d62728" if is_correct else "#555555"
        if is_correct:
            rect = plt.Rectangle((0.0, row_y), 1.0, row_height,
                                 transform=ax.transAxes, facecolor="#ffebee",
                                 edgecolor="none", alpha=0.5, zorder=-1)
            ax.add_patch(rect)
        ax.text(col_starts[0] + col_widths[0] / 2, row_y + row_height / 2,
                str(i + 1), fontsize=8 * fs, ha="center", va="center",
                transform=ax.transAxes, color=row_color,
                fontweight="bold" if is_correct else "normal")
        ax.text(col_starts[1] + col_widths[1] / 2, row_y + row_height / 2,
                f"{cand['structure_score']:.4f}", fontsize=8 * fs, ha="center",
                va="center", transform=ax.transAxes, color=row_color)
        smi = cand["smiles"]
        if len(smi) > 50:
            smi = smi[:47] + "..."
        ax.text(col_starts[2] + 0.01, row_y + row_height / 2,
                smi, fontsize=8 * fs, ha="left", va="center",
                transform=ax.transAxes, color=row_color, fontfamily="monospace")

    ax.plot([0.0, 1.0], [table_bottom - row_height, table_bottom - row_height],
            color="black", linewidth=0.4, transform=ax.transAxes, clip_on=False)


def find_case_study_pair(long_df: pd.DataFrame, spectra: Dict[str, dict],
                         method: str = "DeepMass") -> Tuple[dict, dict]:
    """搜索 Ambiguous(rank>1, 低SNR) vs Confident(rank==1, 高SNR) 案例对。
    条件（同 CASMI）: 候选 ≥6、InChIKey-14 唯一、ambiguous 的 top-3 恰好 1 个正确、
    score 百分位接近（±5pp 优先，±10pp 兜底）。confident 按 score_pct 分桶加速。"""
    sub = long_df[(long_df["method"] == method) & (long_df["snr"].notna())].copy()
    ambiguous = sub[(sub["rank"] > 1) & (sub["snr"] < 2) & (sub["snr"] > 0.01)]
    confident = sub[(sub["rank"] == 1) & (sub["snr"] > 2)]
    print(f"  Case-search candidates: ambiguous={len(ambiguous)}, "
          f"confident={len(confident)}")

    # 缓存: 候选数 / InChIKey 唯一性 / top-3 正确数
    cc_cache: Dict[str, int] = {}
    uniq_cache: Dict[str, bool] = {}
    top3_cache: Dict[str, int] = {}

    def _n_candidates(qid: str) -> int:
        if qid not in cc_cache:
            path = os.path.join(DEEPMASS_DIR, f"{qid}.csv")
            if os.path.exists(path):
                with open(path, "r", encoding="utf-8") as f:
                    cc_cache[qid] = sum(1 for _ in f) - 1
            else:
                cc_cache[qid] = 0
        return max(cc_cache[qid], 0)

    def _has_unique_inchikeys(qid: str) -> bool:
        if qid not in uniq_cache:
            cands = load_candidates(qid, DEEPMASS_DIR)
            prefixes = [c["inchikey"][:14].upper()
                        for c in cands if c["inchikey"]]
            uniq_cache[qid] = len(prefixes) == len(set(prefixes)) and len(prefixes) > 0
        return uniq_cache[qid]

    def _top3_correct_count(qid: str) -> int:
        if qid not in top3_cache:
            spectrum = spectra.get(qid, {})
            correct_ik = spectrum.get("inchikey", "")
            cands = load_candidates(qid, DEEPMASS_DIR)
            if not correct_ik:
                top3_cache[qid] = 0
            else:
                prefix = correct_ik[:14].upper()
                top3_cache[qid] = sum(
                    1 for c in cands[:3]
                    if c["inchikey"][:14].upper() == prefix)
        return top3_cache[qid]

    # confident 按 score_pct 分桶（0..100）
    conf_buckets: Dict[int, List] = {}
    for _, rc in confident.iterrows():
        conf_buckets.setdefault(int(rc["score_pct"]), []).append(rc)

    def _search(band: int, require_gt50: bool):
        best_pair, best_score = None, -1.0
        for _, ra in ambiguous.iterrows():
            da, sa = ra["score_pct"], ra["snr"]
            if require_gt50 and da <= 50:
                continue
            if _n_candidates(ra["identifier"]) < 6 or \
                    not _has_unique_inchikeys(ra["identifier"]) or \
                    _top3_correct_count(ra["identifier"]) != 1:
                continue
            lo_b = max(0, int(da) - band)
            hi_b = min(100, int(da) + band)
            for b in range(lo_b, hi_b + 1):
                for rc in conf_buckets.get(b, []):
                    dc, sc = rc["score_pct"], rc["snr"]
                    if require_gt50 and dc <= 50:
                        continue
                    if abs(da - dc) >= band:
                        continue
                    if _n_candidates(rc["identifier"]) < 6 or \
                            not _has_unique_inchikeys(rc["identifier"]):
                        continue
                    ratio = sc / max(sa, 0.001)
                    if band == 5:
                        bonus = 0.3 if da >= dc else 0.0
                        pair_score = (1.0 - abs(da - dc) / 50) + \
                            min(ratio / 50, 1.0) + bonus
                    else:
                        bonus = 0.2 if da >= dc else 0.0
                        pair_score = (1.0 - abs(da - dc) / 60) + \
                            min(ratio / 100, 0.5) + bonus
                    if pair_score > best_score:
                        best_score = pair_score
                        best_pair = (ra, rc)
        return best_pair

    best_pair = _search(5, True) or _search(10, False)
    if best_pair is None:
        raise RuntimeError("Could not find suitable case study pair")

    row_a, row_c = best_pair
    print(f"  Case 1 (Ambiguous): {row_a['identifier']}, score={row_a['match_score']:.4f}, "
          f"rank={int(row_a['rank'])}, SNR={row_a['snr']:.2f}")
    print(f"  Case 2 (Confident): {row_c['identifier']}, score={row_c['match_score']:.4f}, "
          f"rank={int(row_c['rank'])}, SNR={row_c['snr']:.2f}")
    print(f"  Score diff: {abs(row_a['match_score'] - row_c['match_score']):.4f}")

    def _info(row):
        return {"challenge": row["identifier"],
                "spectrum": spectra.get(row["identifier"], {}),
                "score": row["match_score"], "rank": int(row["rank"]),
                "snr": float(row["snr"])}
    return _info(row_a), _info(row_c)


def draw_panel_b(fig, gs, long_df, spectra, compact=False):
    """Panel B: 案例研究（谱图在上、候选表在下，两例并排）。gs: 2×2 GridSpec。"""
    fs = COMPACT_FS if compact else 1.0
    case1, case2 = find_case_study_pair(long_df, spectra, method="DeepMass")

    first_ax = None
    for col_idx, (case_info, subtitle) in enumerate([
        (case1, "Ambiguous — High Score, Low Confidence"),
        (case2, "Confident — High Score, High Confidence"),
    ]):
        ax_spec = fig.add_subplot(gs[0, col_idx])
        ax_tbl = fig.add_subplot(gs[1, col_idx])
        if col_idx == 0:
            first_ax = ax_spec

        _plot_spectrum(ax_spec, case_info["spectrum"].get("peaks", []))

        formula = case_info["spectrum"].get("formula", "")
        adduct = case_info["spectrum"].get("adduct", "")
        ax_spec.set_title(
            f"Sp.{col_idx + 1}: {case_info['challenge']}  {formula}  {adduct}",
            fontsize=10 * fs, fontweight="bold", loc="center")

        candidates = load_candidates(case_info["challenge"], DEEPMASS_DIR)
        correct_inchikey = case_info["spectrum"].get("inchikey", "")
        top_score = candidates[0]["structure_score"] if candidates else 0.0
        _draw_candidate_table(
            ax_tbl, candidates, correct_inchikey,
            title=f"Spectrum {col_idx + 1}: {subtitle}",
            top_score_title=f"{top_score:.4f}",
            snr_value=case_info["snr"], compact=compact)

        if col_idx == 0:
            explanation = ("Even with a moderately high Structure Score, the top candidates "
                           "are nearly indistinguishable.\nLow SNR → the annotation cannot be trusted.")
        else:
            explanation = ("The correct hit clearly dominates the candidate list with high "
                           "Structure Score.\nHigh SNR → the annotation is reliable and can be trusted.")
        ax_tbl.text(0.5, -0.10, explanation, transform=ax_tbl.transAxes,
                    fontsize=8.5 * fs, ha="center", va="top", style="italic",
                    color="#444444",
                    bbox=dict(boxstyle="round,pad=0.3", facecolor="#f8f8f8",
                              edgecolor="#dddddd", alpha=0.85))
    return first_ax


def panel_b_figure(long_df, spectra):
    fig = plt.figure(figsize=(16, 9))
    gs = fig.add_gridspec(2, 2, left=0.04, right=0.97, bottom=0.06, top=0.95,
                          hspace=0.30, wspace=0.22, height_ratios=[1.0, 1.15])
    draw_panel_b(fig, gs, long_df, spectra, compact=False)
    return fig


# =============================================================================
# 6. Panel C – ROC 对比 + ΔAUC 柱状图
# =============================================================================

def _run_lr_cv(X, y, n_splits=5, seed=42):
    """5-fold stratified CV. StandardScaler fitted per fold on training data."""
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    y_true_all, y_prob_all = [], []
    for train_idx, val_idx in skf.split(X, y):
        scaler = StandardScaler()
        X_train_s = scaler.fit_transform(X[train_idx])
        X_val_s = scaler.transform(X[val_idx])
        model = LogisticRegression(solver="lbfgs", max_iter=5000, random_state=seed)
        model.fit(X_train_s, y[train_idx])
        y_prob_all.extend(model.predict_proba(X_val_s)[:, 1])
        y_true_all.extend(y[val_idx])
    return np.array(y_true_all), np.array(y_prob_all)


def _bootstrap_roc(y_true, y_prob, n_boot=200, seed=42):
    """Bootstrap ROC curves → mean TPR at fixed FPR grid."""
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
    if len(tprs) == 0:
        return base_fpr, np.full(100, np.nan)
    return base_fpr, np.mean(tprs, axis=0)


def draw_panel_c(fig, gs, long_df, compact=False):
    """Panel C: ROC（Score Only 虚线 vs Score+SNR 实线）+ 右下 ΔAUC 柱状图。
    gs: 1×1 GridSpec 或单个 SubplotSpec。"""
    fs = COMPACT_FS if compact else 1.0
    spec = gs[0] if isinstance(gs, GridSpec) else gs
    ax_roc = fig.add_subplot(spec)
    ax_roc.plot([0, 1], [0, 1], "--", color="grey", linewidth=0.8, zorder=0)

    delta_aucs: Dict[str, float] = {}
    for method in METHODS:
        sub = long_df[(long_df["method"] == method) &
                      long_df["match_score"].notna() &
                      long_df["snr"].notna() &
                      long_df["correct"].notna()].copy()
        if len(sub) < 30 or sub["correct"].nunique() < 2:
            print(f"  Panel C: {method} — insufficient data, skipping")
            continue
        sub["score_norm_pct"] = sub["match_score"].rank(pct=True) * 100
        sub["snr_norm_pct"] = sub["snr"].rank(pct=True) * 100
        X_score = sub[["score_norm_pct"]].values
        X_both = sub[["score_norm_pct", "snr_norm_pct"]].values
        y = sub["correct"].values

        yt1, yp1 = _run_lr_cv(X_score, y)
        yt2, yp2 = _run_lr_cv(X_both, y)
        auc1 = roc_auc_score(yt1, yp1)
        auc2 = roc_auc_score(yt2, yp2)
        delta_aucs[method] = (auc2 - auc1) / auc1 * 100

        c = PALETTE[method]
        fpr1, tm1 = _bootstrap_roc(yt1, yp1)
        ax_roc.plot(fpr1, tm1, color=c, linewidth=1.3 * fs, linestyle="--", alpha=0.65)
        fpr2, tm2 = _bootstrap_roc(yt2, yp2)
        ax_roc.plot(fpr2, tm2, color=c, linewidth=1.9 * fs, linestyle="-",
                    label=f"{LABELS[method]}  (ΔAUC={delta_aucs[method]:+.1f}%)")
        print(f"  {method}: AUC_score={auc1:.4f}, AUC_both={auc2:.4f}, "
              f"ΔAUC={delta_aucs[method]:+.1f}%")

    ax_roc.set_xlabel("False Positive Rate", fontsize=13 * fs)
    ax_roc.set_ylabel("True Positive Rate", fontsize=13 * fs)
    ax_roc.spines["top"].set_visible(False)
    ax_roc.spines["right"].set_visible(False)
    ax_roc.tick_params(labelsize=9 * fs)
    ax_roc.legend(loc="lower right", fontsize=8.5 * fs, frameon=True,
                  facecolor="white", edgecolor="#cccccc", framealpha=0.85)

    style_handles = [
        plt.Line2D([0], [0], color="black", linewidth=1.4 * fs, linestyle="--",
                   label="Score Only"),
        plt.Line2D([0], [0], color="black", linewidth=1.9 * fs, linestyle="-",
                   label="Score + SNR"),
    ]
    leg2 = ax_roc.legend(handles=style_handles, loc="upper left", fontsize=8.5 * fs,
                         frameon=True, facecolor="white", edgecolor="#cccccc",
                         framealpha=0.85)
    ax_roc.add_artist(leg2)

    # ---- ΔAUC 柱状图（右下角插入） ----
    # ΔAUC 柱状图（右下角插入）: [x0, y0, w, h] 显式定位, 上移避免压 ROC 曲线
    ax_bar = ax_roc.inset_axes([0.648, 0.09, 0.32, 0.30])
    methods_w_data = [m for m in METHODS if m in delta_aucs]
    if methods_w_data:
        colors = [PALETTE[m] for m in methods_w_data]
        labels = [LABELS[m] for m in methods_w_data]
        values = [delta_aucs[m] for m in methods_w_data]
        x_pos = range(len(methods_w_data))
        bars = ax_bar.bar(x_pos, values, color=colors, width=0.55,
                          edgecolor="white", linewidth=0.5)
        ax_bar.set_xticks(list(x_pos))
        ax_bar.set_xticklabels(labels, fontsize=8 * fs, rotation=30, ha="right")
        ax_bar.set_ylabel("ΔAUC (%)", fontsize=8.5 * fs)
        ax_bar.axhline(y=0, color="black", linewidth=0.6)
        ax_bar.spines["top"].set_visible(False)
        ax_bar.spines["right"].set_visible(False)
        ax_bar.tick_params(labelsize=8.5 * fs)
        for bar, val in zip(bars, values):
            y_pos = bar.get_height()
            offset = 0.3 if y_pos >= 0 else -0.8
            ax_bar.text(bar.get_x() + bar.get_width() / 2, y_pos + offset,
                        f"{val:+.1f}%", ha="center",
                        va="bottom" if y_pos >= 0 else "top",
                        fontsize=8 * fs, fontweight="bold")
        ax_bar.set_title("AUC Improvement (%)", fontsize=9 * fs, fontweight="bold",
                         pad=9)
    return ax_roc


def panel_c_figure(long_df):
    fig = plt.figure(figsize=(9, 6.5))
    gs = fig.add_gridspec(1, 1, left=0.10, right=0.96, bottom=0.10, top=0.93)
    draw_panel_c(fig, gs, long_df, compact=False)
    return fig


# =============================================================================
# 7. Panel D – 小提琴图: x=True Annotation, y=SpecSNR, 按方法分组
# =============================================================================

def draw_panel_d(fig, gs, long_df, compact=False):
    """小提琴图: 每方法 Correct/Incorrect 的 SpecSNR 分布（log 轴）。
    gs: 1×1 GridSpec 或单个 SubplotSpec。"""
    fs = COMPACT_FS if compact else 1.0
    spec = gs[0] if isinstance(gs, GridSpec) else gs
    ax = fig.add_subplot(spec)

    bin_order = ["Correct", "Incorrect"]
    plot_data: Dict[str, Dict[str, List[float]]] = {}
    plot_data_raw: Dict[str, Dict[str, List[float]]] = {}
    for method in METHODS:
        plot_data[method] = {}
        plot_data_raw[method] = {}
        sub = long_df[(long_df["method"] == method) &
                      long_df["snr_plot"].notna()]
        for bn, mask in (("Correct", sub["correct"] == 1),
                         ("Incorrect", sub["correct"] == 0)):
            plot_data_raw[method][bn] = list(
                sub.loc[mask, "snr"].dropna().values)
            plot_data[method][bn] = list(sub.loc[mask, "snr_plot"].values)

    n_methods = len(METHODS)
    n_bins = len(bin_order)
    positions = []
    for mi in range(n_methods):
        base = mi * (n_bins + 0.6)
        positions.extend([base, base + 1])
    positions = np.array(positions)

    colors = {"Correct": POS_COLOR, "Incorrect": NEG_COLOR}
    for mi, method in enumerate(METHODS):
        for bi, bn in enumerate(bin_order):
            data = plot_data[method][bn]
            if len(data) == 0:
                continue
            pos = positions[mi * n_bins + bi]
            color = colors[bn]
            vp = ax.violinplot(data, positions=[pos], showmeans=False,
                               showmedians=True, showextrema=True, widths=0.75)
            for body in vp["bodies"]:
                body.set_facecolor(color)
                body.set_alpha(0.55)
                body.set_edgecolor(color)
                body.set_linewidth(0.8)
            for partname in ("cbars", "cmins", "cmaxes", "cmedians"):
                if partname in vp:
                    vp[partname].set_color(color)
                    vp[partname].set_linewidth(0.8)

    # Mann-Whitney U: Correct vs Incorrect（每方法, 用原始 SNR 值）
    y_max = SNR_LOG_MAX
    for mi, method in enumerate(METHODS):
        data_c = plot_data_raw[method]["Correct"]
        data_i = plot_data_raw[method]["Incorrect"]
        p_val = None
        if len(data_c) >= 3 and len(data_i) >= 3:
            try:
                _, p_val = stats.mannwhitneyu(data_c, data_i,
                                              alternative="two-sided")
            except Exception:
                p_val = None
        base = mi * (n_bins + 0.6)
        if p_val is not None:
            _draw_significance_bracket(ax, base, base + 1, y_max + 0.15, 0.10,
                                       p_val, fontsize=8 * fs)

    tick_positions = [mi * (n_bins + 0.6) + 0.5 for mi in range(n_methods)]
    ax.set_xticks(tick_positions)
    ax.set_xticklabels([LABELS[m] for m in METHODS], fontsize=10 * fs,
                       rotation=25, ha="right")
    ax.set_xlim(-0.8, positions[-1] + 0.8)
    ax.set_ylabel("SpecSNR (log10(1+SNR))", fontsize=13 * fs)
    ax.set_ylim(0, y_max + 0.45)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(labelsize=9 * fs)

    legend_handles = [
        plt.Rectangle((0, 0), 1, 1, facecolor=colors[bn], alpha=0.55,
                      edgecolor=colors[bn], linewidth=0.8, label=bn)
        for bn in bin_order
    ]
    # 图例置于右上方图外侧（bbox_to_anchor 越界, savefig bbox="tight" 自动扩展画布）
    ax.legend(handles=legend_handles, loc="upper left", bbox_to_anchor=(1.02, 1.0),
              fontsize=9 * fs, frameon=True, facecolor="white", edgecolor="#cccccc",
              framealpha=0.9, title="True Annotation", title_fontsize=9 * fs)

    # n 标注
    for mi, method in enumerate(METHODS):
        base = mi * (n_bins + 0.6)
        for bi, bn in enumerate(bin_order):
            n = len(plot_data[method][bn])
            if n > 0:
                ax.text(base + bi, 0.02, f"n={n}", ha="center", va="bottom",
                        fontsize=8 * fs, color="#555555")
    return ax


def panel_d_figure(long_df):
    fig = plt.figure(figsize=(11, 6.5))
    gs = fig.add_gridspec(1, 1, left=0.08, right=0.96, bottom=0.10, top=0.92)
    draw_panel_d(fig, gs, long_df, compact=False)
    return fig


# =============================================================================
# 8. 拼接总图
# =============================================================================

def render_stitched(long_df, spectra):
    """约 3×3 等宽排布:
    Row 0: Panel A (1×3 子图, 每列 = 1/3 图宽)
    Row 1: Panel B (2 列, 每列 = 1/3 图宽, 即 B = 2×C/D) | Panel C/D (1 列 = 1/3 图宽)
    → 每行三列等宽, 图宽与 plot_massspecgym_figure_5Da 一致 (17.5)。"""
    fig = plt.figure(figsize=(FIG_WIDTH, FIG_HEIGHT), facecolor="white")
    gs = fig.add_gridspec(2, 1, height_ratios=[1.0, 1.25],
                          left=0.035, right=0.995, bottom=0.03, top=0.945,
                          hspace=0.20)

    # ---- Row 0: Panel A (1×3, 整宽) ----
    gsA = gs[0].subgridspec(1, 3, wspace=0.14)
    axes_a = draw_panel_a(fig, gsA, long_df, compact=True)

    # 图例置于子图区上方空白（gs top=0.945 之上），避免遮挡
    leg_handles = [
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#1f77b4",
                   markersize=8, label="Correct (rank = 1)"),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#d62728",
                   markersize=8, label="Incorrect (rank > 1)"),
    ]
    fig.legend(handles=leg_handles, loc="upper center", ncol=2, fontsize=9,
               frameon=True, facecolor="white", edgecolor="#cccccc", framealpha=0.9,
               bbox_to_anchor=(0.38, 0.99))

    # ---- Row 1: B(左, 2 列) | C/D(右) —— B = 2×C/D, 各列等宽 ----
    gs_row1 = gs[1].subgridspec(1, 2, width_ratios=[2.0, 1.0], wspace=0.20)
    gsB = gs_row1[0].subgridspec(2, 2, wspace=0.14, hspace=0.22,
                                 height_ratios=[1.0, 1.15])
    draw_panel_b(fig, gsB, long_df, spectra, compact=True)

    gsCD = gs_row1[1].subgridspec(2, 1, hspace=0.32)
    draw_panel_c(fig, gsCD[0], long_df, compact=True)
    draw_panel_d(fig, gsCD[1], long_df, compact=True)

    return fig


# =============================================================================
# 9. Main
# =============================================================================

def main():
    print("=" * 70)
    print("CASMI SNR Figure Pipeline (DeepMass / MetFrag / SIRIUS)")
    print("=" * 70)

    print("\n[1/5] Loading benchmark data...")
    long_df = read_and_reshape(CSV_PATH)

    print("\n[2/5] Loading spectra from CASMI MGF...")
    spectra = parse_mgf_spectra(MGF_PATH)

    print("\n[3/5] Generating Panel A (Hexbin density)...")
    fig_a = panel_a_figure(long_df)
    fig_a.savefig(os.path.join(OUT_DIR, "PanelA_CASMI.pdf"), dpi=DPI)
    plt.close(fig_a)

    print("\n[4/5] Generating Panels B/C/D...")
    fig_b = panel_b_figure(long_df, spectra)
    fig_b.savefig(os.path.join(OUT_DIR, "PanelB_CASMI.pdf"), dpi=DPI)
    plt.close(fig_b)

    fig_c = panel_c_figure(long_df)
    fig_c.savefig(os.path.join(OUT_DIR, "PanelC_CASMI.pdf"), dpi=DPI)
    plt.close(fig_c)

    fig_d = panel_d_figure(long_df)
    fig_d.savefig(os.path.join(OUT_DIR, "PanelD_CASMI.pdf"), dpi=DPI)
    plt.close(fig_d)

    print("\n[5/5] Rendering stitched final figure...")
    fig_final = render_stitched(long_df, spectra)
    for fmt, fname in [("PDF", "Figure_CASMI_SNR.pdf"),
                       ("PNG", "Figure_CASMI_SNR.png")]:
        fpath = os.path.join(OUT_DIR, fname)
        try:
            fig_final.savefig(fpath, dpi=DPI)
            print(f"  {fmt}: {fpath}")
        except PermissionError:
            print(f"  {fmt}: permission denied (file locked), skipping.")
    plt.close(fig_final)

    print(f"\nAll outputs in: {OUT_DIR}")
    print("=" * 70)


if __name__ == "__main__":
    main()
