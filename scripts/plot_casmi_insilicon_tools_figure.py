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
  B – 案例研究: Ambiguous vs Confident (DeepMass, 谱图 + 候选得分阶梯图, 条形右侧
      标注 2D 化合物结构) Score 与 SNR 的差异/优势: Score 只给出候选排名,
      近平局时无法分辨; SNR 独立度量谱图质量, 低 SNR 警示注解不可信
      (案例 1 为非脂类近平局对: 分数并列但结构差异大)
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
import io
import re
import warnings
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.offsetbox import OffsetImage, AnnotationBbox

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
    fig = plt.figure(figsize=(13.8, 4.48))  # 高度较原 5.6 压缩 20%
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

def _parse_formula(formula: str) -> Dict[str, int]:
    """分子式 → 元素计数, 如 'C34H58O4' → {'C':34, 'H':58, 'O':4}"""
    out: Dict[str, int] = {}
    for el, num in re.findall(r"([A-Z][a-z]?)(\d*)", formula or ""):
        out[el] = int(num) if num else 1
    return out


def _is_lipid_like(formula: str) -> bool:
    """按分子式启发式判断是否脂类（长链脂肪酸/酯、磷脂等）。
    Panel B 的歧义案例不使用脂类，避免「长链同系物靠分子式即判对」的琐碎示例。"""
    d = _parse_formula(formula)
    c_atoms = d.get("C", 0)
    n_atoms = d.get("N", 0)
    o_atoms = d.get("O", 0)
    p_atoms = d.get("P", 0)
    if p_atoms > 0 and c_atoms >= 12:          # 磷脂
        return True
    if n_atoms == 0 and c_atoms >= 18 and o_atoms <= 5:   # 长链脂肪酸/酯
        return True
    if c_atoms >= 30 and o_atoms <= 8 and n_atoms <= 1:
        return True
    return False


# ---- 2D 结构渲染（RDKit + PIL, 可选依赖） ----
try:
    from rdkit import Chem
    from rdkit.Chem.Draw import rdMolDraw2D
    from PIL import Image
    RDKIT_OK = True
except Exception:
    RDKIT_OK = False

_MOL_IMG_CACHE: Dict[str, object] = {}


def _mol_image(smiles: str):
    """SMILES → 透明背景 RGBA PIL 图像（2D 结构）; 解析失败返回 None。
    结果按 SMILES 缓存, 高分辨率渲染保证 600 dpi 输出清晰。"""
    if not RDKIT_OK or not smiles:
        return None
    if smiles not in _MOL_IMG_CACHE:
        img = None
        try:
            mol = Chem.MolFromSmiles(smiles)
            if mol is not None:
                d = rdMolDraw2D.MolDraw2DCairo(800, 400)
                opts = d.drawOptions()
                opts.clearBackground = False
                opts.backgroundColour = (0, 0, 0, 0)
                opts.bondLineWidth = 3
                opts.padding = 0.06
                rdMolDraw2D.PrepareAndDrawMolecule(d, mol)
                d.FinishDrawing()
                img = Image.open(io.BytesIO(d.GetDrawingText())).convert("RGBA")
        except Exception:
            img = None
        _MOL_IMG_CACHE[smiles] = img
    return _MOL_IMG_CACHE[smiles]


def _plot_spectrum(ax, peaks: List[Tuple[float, float]], color: str = "#1a1a1a",
                   linewidth: float = 1.0, alpha: float = 1.0):
    if not peaks:
        ax.text(0.5, 0.5, "No peaks", ha="center", va="center",
                transform=ax.transAxes)
        return
    mz_array = np.array([p[0] for p in peaks])
    int_array = np.array([p[1] for p in peaks])
    max_int = int_array.max()
    if max_int > 0:
        int_array = int_array / max_int
    keep = int_array > 0.001
    mz_array, int_array = mz_array[keep], int_array[keep]
    # 竖线谱: 加粗、不透明、深色, 顶部留白让峰形更清晰
    ax.vlines(mz_array, 0, int_array, color=color, linewidth=linewidth,
              alpha=alpha)
    ax.axhline(y=0, color="black", linewidth=0.6)
    ax.set_ylim(-0.02, 1.08)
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
            formula = row[2].strip() if len(row) > 2 else ""
            ss_str = row[7].strip() if len(row) > 7 else ""
            try:
                ss = float(ss_str) if ss_str else 0.0
            except ValueError:
                ss = 0.0
            candidates.append({"title": row[1].strip(), "smiles": smiles,
                               "inchikey": inchikey, "formula": formula,
                               "structure_score": ss})
    return candidates


def _draw_score_ladder(ax, candidates: List[dict], correct_inchikey: str,
                       title: str, n_show: int = 5, compact: bool = False):
    """候选得分阶梯图: 横条 = top-n 候选的 Structure Score（rank 1 在最上）,
    正确候选红色高亮, 每个条形右侧标注 2D 化合物结构 (RDKit),
    top-1/top-2 条形末端之间标注 ΔScore 水平括号。
    与纯文本候选表相比, 阶梯图能直观呈现 Score 排名的「近平局 vs 明显领先」,
    从而对照 SNR 高/低说明两者差异。"""
    fs = COMPACT_FS if compact else 1.0
    top = candidates[:n_show]
    if not top:
        ax.axis("off")
        return

    correct_prefix = correct_inchikey[:14].upper()
    scores = np.array([c["structure_score"] for c in top], dtype=float)
    y_pos = np.arange(len(top))[::-1]  # rank 1 在最上方
    is_correct = [c["inchikey"][:14].upper() == correct_prefix for c in top]
    bar_colors = ["#d62728" if ic else "#9e9e9e" for ic in is_correct]

    ax.barh(y_pos, scores, height=0.55, color=bar_colors,
            edgecolor="none", zorder=3)

    # y 轴标签: "rank. 候选名", 正确候选红色加粗 + ✓
    # 多库合并标题取首个名称; 空标题回退为分子式
    labels = []
    for i, c in enumerate(top):
        t = (c["title"] or "").split("|")[0].strip() or c.get("formula", "")
        if len(t) > 26:
            t = t[:24] + "…"
        labels.append(f"{i + 1}. {t}" + ("  ✓" if is_correct[i] else ""))
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=7.5 * fs)
    for lab, ic in zip(ax.get_yticklabels(), is_correct):
        if ic:
            lab.set_color("#d62728")
            lab.set_fontweight("bold")

    # 先定坐标范围, 再按行距计算结构图尺寸
    ax.set_xlim(0, max(scores) + 0.11)
    ax.set_ylim(-0.60, y_pos[0] + 1.35)

    # top-1 与 top-2 条形末端之间的 ΔScore 水平双箭头（上方, 不遮挡结构图）;
    # 近平局时括号强制最小宽度, 保证可读
    if len(top) >= 2:
        x1, x2 = float(scores[0]), float(scores[1])
        x_lo, x_hi = sorted((x1, x2))
        x_mid = (x_lo + x_hi) / 2
        half_w = max((x_hi - x_lo) / 2, 0.015)
        x_lo, x_hi = x_mid - half_w, x_mid + half_w
        y_bra = y_pos[0] + 0.70
        ax.annotate("", xy=(x_lo, y_bra), xytext=(x_hi, y_bra),
                    arrowprops=dict(arrowstyle="<->", lw=1.0, color="black",
                                    shrinkA=0, shrinkB=0))
        ax.text(x_mid, y_bra + 0.12,
                f"ΔScore = {x1 - x2:.3f}", ha="center", va="bottom",
                fontsize=8.5 * fs, fontweight="bold")

    # 每个条形右侧标注 2D 结构（高度 ≈ 85% 行距, 避免行间重叠）
    y_tr = ax.transData.transform
    pitch_px = abs(y_tr((0.0, 1.0))[1] - y_tr((0.0, 0.0))[1])
    img_h_px = 0.85 * pitch_px
    for y, c in zip(y_pos, top):
        img = _mol_image(c["smiles"])
        if img is None:
            continue
        zoom = img_h_px * 72.0 / (ax.figure.dpi * img.size[1])  # zoom 以磅为单位
        ab = AnnotationBbox(OffsetImage(img, zoom=zoom),
                            (c["structure_score"] + 0.012, y),
                            xycoords="data", frameon=False,
                            box_alignment=(0, 0.5), pad=0, zorder=5)
        ax.add_artist(ab)

    ax.set_xlabel("Structure Score", fontsize=9 * fs)
    ax.tick_params(labelsize=7.5 * fs)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_title(title, fontsize=10 * fs, fontweight="bold")


def find_case_study_pair(long_df: pd.DataFrame, spectra: Dict[str, dict],
                         method: str = "DeepMass") -> Tuple[dict, dict]:
    """搜索 Ambiguous(rank>1, 低SNR) vs Confident(rank==1, 高SNR) 案例对。
    优先使用人工精选案例对（通过质量筛选后直接返回）; 否则自动搜索。
    自动搜索条件: 候选 ≥6、InChIKey-14 唯一、正确答案在 top-3、
    top-1/top-2 接近平局（ΔScore 小）、score 百分位接近（±5pp 优先，±10pp 兜底）。
    歧义案例排除脂类（避免长链同系物等琐碎示例）。"""
    # 精选案例对（案例 1 为非脂类: top-1 与正确答案分数近平局但结构差异大,
    #   Tanimoto≈0.23 骨架不同, 比同系物近平局更有说服力）:
    #   challenge_102: top-1 = 3',4'-demethylenepodophyllotoxin（错, SS 0.0873）,
    #                  正确答案 (rank 2, SS 0.0863) 与 top-1 ΔScore≈0.001,
    #                  SNR=0.69
    #   challenge_358: top-1 = pentoxifylline（对, SS 0.175）, SNR=2.30
    PREFERRED_PAIR = ("challenge_102", "challenge_358")

    sub = long_df[(long_df["method"] == method) & (long_df["snr"].notna())].copy()
    ambiguous = sub[(sub["rank"] > 1) & (sub["snr"] < 2) & (sub["snr"] > 0.01)]
    confident = sub[(sub["rank"] == 1) & (sub["snr"] > 2)]
    # 歧义案例排除脂类
    ambiguous = ambiguous[~ambiguous["identifier"].map(
        lambda qid: _is_lipid_like(spectra.get(qid, {}).get("formula", "")))]
    print(f"  Case-search candidates: ambiguous={len(ambiguous)} "
          f"(non-lipid), confident={len(confident)}")

    # 缓存: 候选数 / InChIKey 唯一性 / 正确答案排名 / top1-top2 ΔScore
    cc_cache: Dict[str, int] = {}
    uniq_cache: Dict[str, bool] = {}
    cr_cache: Dict[str, Optional[int]] = {}
    dss_cache: Dict[str, float] = {}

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

    def _correct_rank(qid: str) -> Optional[int]:
        """正确答案在候选列表中的排名（1 起）, 未找到返回 None。"""
        if qid not in cr_cache:
            correct_ik = spectra.get(qid, {}).get("inchikey", "")
            cands = load_candidates(qid, DEEPMASS_DIR)
            prefix = correct_ik[:14].upper()
            ranks = [i + 1 for i, c in enumerate(cands)
                     if c["inchikey"][:14].upper() == prefix]
            cr_cache[qid] = ranks[0] if ranks else None
        return cr_cache[qid]

    def _delta_ss(qid: str) -> float:
        """top-1 与 top-2 的 Structure Score 差（越小越接近平局）。"""
        if qid not in dss_cache:
            cands = load_candidates(qid, DEEPMASS_DIR)
            dss_cache[qid] = (cands[0]["structure_score"]
                              - cands[1]["structure_score"]
                              if len(cands) >= 2 else 99.0)
        return dss_cache[qid]

    def _ambiguous_bonus(ra: pd.Series) -> float:
        """歧义案例质量分: 近平局 + 正确答案紧邻 top-1 + 低 SNR 对比 + 高分仍错。"""
        dss = _delta_ss(ra["identifier"])
        cr = _correct_rank(ra["identifier"])
        tie = max(0.0, 1.0 - dss / 0.04)            # top-1/top-2 越平局越有说服力
        near = 1.0 if cr == 2 else (0.5 if cr == 3 else 0.0)
        contrast = (2.0 - ra["snr"]) / 2.0          # SNR 越低, 与高 SNR 案例对比越强
        top = min(ra["match_score"] / 0.20, 1.0)    # 「高分仍错」比低分错更有说服力
        return 1.0 * tie + 0.8 * near + 0.5 * contrast + 0.4 * top

    # ---- 1) 精选案例对优先 ----
    qa, qc = PREFERRED_PAIR
    pref_pair = None
    row_a = sub[sub["identifier"] == qa]
    row_c = sub[sub["identifier"] == qc]
    if (len(row_a) == 1 and len(row_c) == 1
            and 0.01 < row_a.iloc[0]["snr"] < 2 and row_a.iloc[0]["rank"] > 1
            and row_c.iloc[0]["snr"] > 2 and row_c.iloc[0]["rank"] == 1
            and not _is_lipid_like(spectra.get(qa, {}).get("formula", ""))
            and _n_candidates(qa) >= 6 and _has_unique_inchikeys(qa)
            and _correct_rank(qa) in (2, 3)
            and _n_candidates(qc) >= 6 and _has_unique_inchikeys(qc)):
        pref_pair = (row_a.iloc[0], row_c.iloc[0])
        print(f"  Using curated case pair: {qa} vs {qc}")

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
                    _correct_rank(ra["identifier"]) not in (2, 3):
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
                    bonus = 0.2 if da >= dc else 0.0
                    pair_score = (1.0 - abs(da - dc) / 50) + \
                        0.6 * _ambiguous_bonus(ra) + bonus
                    if pair_score > best_score:
                        best_score = pair_score
                        best_pair = (ra, rc)
        return best_pair

    best_pair = pref_pair or _search(5, True) or _search(10, False)
    if best_pair is None:
        raise RuntimeError("Could not find suitable case study pair")

    row_a, row_c = best_pair
    print(f"  Case 1 (Ambiguous): {row_a['identifier']}, score={row_a['match_score']:.4f}, "
          f"rank={int(row_a['rank'])}, SNR={row_a['snr']:.2f}, "
          f"correct_rank={_correct_rank(row_a['identifier'])}, "
          f"ΔScore={_delta_ss(row_a['identifier']):.4f}")
    print(f"  Case 2 (Confident): {row_c['identifier']}, score={row_c['match_score']:.4f}, "
          f"rank={int(row_c['rank'])}, SNR={row_c['snr']:.2f}, "
          f"ΔScore={_delta_ss(row_c['identifier']):.4f}")
    print(f"  Score diff: {abs(row_a['match_score'] - row_c['match_score']):.4f}")

    def _info(row):
        return {"challenge": row["identifier"],
                "spectrum": spectra.get(row["identifier"], {}),
                "score": row["match_score"], "rank": int(row["rank"]),
                "snr": float(row["snr"])}
    return _info(row_a), _info(row_c)


def draw_panel_b(fig, gs, long_df, spectra, compact=False):
    """Panel B: SNR 与 Score 差异/优势案例研究（谱图在上、得分阶梯图在下, 两例并排）。
    gs: 2×2 GridSpec。案例 1 = 低 SNR 歧义案例（非脂类）, 案例 2 = 高 SNR 自信案例。"""
    fs = COMPACT_FS if compact else 1.0
    case1, case2 = find_case_study_pair(long_df, spectra, method="DeepMass")

    first_ax = None
    for col_idx, (case_info, subtitle) in enumerate([
        (case1, "Ambiguous — near-tie Score, low SNR"),
        (case2, "Confident — high Score, high SNR"),
    ]):
        ax_spec = fig.add_subplot(gs[0, col_idx])
        ax_lad = fig.add_subplot(gs[1, col_idx])
        if col_idx == 0:
            first_ax = ax_spec

        _plot_spectrum(ax_spec, case_info["spectrum"].get("peaks", []))

        # SNR 徽标（谱图内左上角）: 低=红 / 高=绿
        snr = case_info["snr"]
        snr_low = snr < 2
        snr_color = "#d62728" if snr_low else "#2ca02c"
        ax_spec.text(0.02, 0.96, f"SNR = {snr:.2f}  ({'LOW' if snr_low else 'HIGH'})",
                     transform=ax_spec.transAxes, ha="left", va="top",
                     fontsize=10 * fs, fontweight="bold", color=snr_color)

        formula = case_info["spectrum"].get("formula", "")
        adduct = case_info["spectrum"].get("adduct", "")
        ax_spec.set_title(
            f"Sp.{col_idx + 1}: {case_info['challenge']}  {formula}  {adduct}",
            fontsize=10 * fs, fontweight="bold", loc="center")

        candidates = load_candidates(case_info["challenge"], DEEPMASS_DIR)
        correct_inchikey = case_info["spectrum"].get("inchikey", "")
        _draw_score_ladder(ax_lad, candidates, correct_inchikey, subtitle,
                           compact=compact)
    return first_ax


def panel_b_figure(long_df, spectra):
    fig = plt.figure(figsize=(16, 9))
    gs = fig.add_gridspec(2, 2, left=0.04, right=0.97, bottom=0.06, top=0.95,
                          hspace=0.30, wspace=0.22, height_ratios=[0.8, 1.35])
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
    ax.set_xticklabels([LABELS[m] for m in METHODS], fontsize=10 * fs)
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
    # Row 0 (Panel A) 压缩 20% (1.0→0.8), 省出的高度给 Row 1 (B/C/D)
    gs = fig.add_gridspec(2, 1, height_ratios=[0.8, 1.45],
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
    # 谱图行压缩 20% (0.8), 余量给得分阶梯行, 使右侧 2D 结构更大更清晰
    gsB = gs_row1[0].subgridspec(2, 2, wspace=0.14, hspace=0.22,
                                 height_ratios=[0.8, 1.35])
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
