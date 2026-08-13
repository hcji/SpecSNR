#!/usr/bin/env python3
"""
GNPS-pseudo 多面板图（风格偏向 v0 的 figure_gnps_pseudo_2.py）。

面板内容:
  a – 工作流程图（数字动态化）
  b – 三合一: Venn | 谱相似度分布 (Violin) | 化学空间扩展（堆积条形 + 骨架对比）
  c – SpecSNR 阈值双 y 轴（保留谱数 log 轴 + cosine≥0.75 高相似重叠 %，
      推荐阈值区间 1.5–2.5 + 动态数据表格）
  d – Box（按预测分组的结构相似度）+ hexbin 散点（prediction_score × 结构相似度）
  e – 4 个 mirror 谱 + 结构示例（谱峰与 SNR 均动态取自 overlap/deepmass 结果）

输出（analysis/GNPS_deepmass/figure_output/）:
  - 逐面板: panel_a_flowchart / panel_b_combined / panel_c_dual_y /
            panel_d1_box / panel_d2_scatter / panel_e_example_1..4  (.tif + .svg)
  - 拼图:   Figure_GNPS_pseudo.pdf / .png   （17.5 in 宽, 字号体系与
            plot_casmi_insilicon_tools_figure 一致）
"""

from __future__ import annotations

import os, json, warnings, pickle, io
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import mannwhitneyu, gaussian_kde

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
from matplotlib.patches import FancyBboxPatch, Circle
import matplotlib.patches as mpatches

# Try RDKit
try:
    from rdkit import Chem, RDLogger
    from rdkit.Chem import Draw, AllChem
    from rdkit.Chem.Scaffolds import MurckoScaffold
    from rdkit.Chem.Draw import rdMolDraw2D
    RDLogger.logger().setLevel(RDLogger.ERROR)
    HAS_RDKIT = True
except ImportError:
    HAS_RDKIT = False

warnings.filterwarnings("ignore")

# =============================================================================
# 0. Configuration
# =============================================================================

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OVERLAP_CSV = os.path.join(BASE_DIR, "analysis", "GNPS_vs_NIST23", "gnps_nist_overlap.csv")
OVERLAP_JSON = os.path.join(BASE_DIR, "analysis", "GNPS_vs_NIST23", "gnps_nist_overlap.json")
NIST_META_PKL = os.path.join(BASE_DIR, "analysis", "GNPS_vs_NIST23", "nist_metadata_cache.pkl")
DM_RESULTS_CSV = os.path.join(BASE_DIR, "analysis", "GNPS_deepmass", "GNPS_deepmass_results.csv")
LR_MODEL_PKL = os.path.join(BASE_DIR, "analysis", "GNPS_deepmass", "lr_model.pkl")
OUT_DIR = os.path.join(BASE_DIR, "analysis", "GNPS_deepmass", "figure_output")
# GNPS 全量清洗富集库（韦恩图对比基准; 来自 v0 数据目录, 与本项目 data/GNPS 同源）
ALL_GNPS_CSV = r"D:\MassSNR v0\data\ALL_GNPS_cleaned_enriched.csv"
ALL_GNPS_CACHE = os.path.join(BASE_DIR, "analysis", "GNPS_deepmass", "_cache")

DPI = 600
FIG_WIDTH = 17.5        # 与 plot_casmi_insilicon_tools_figure / plot_massspecgym_figure_5Da 一致
FIG_HEIGHT = 16.9       # 3 行布局; Row0 (A+B) 与 Row2 (E) 高度缩至 65% 后,
                        # (0.65+1.0+0.65*1.05)/3.05 * 22.0 ≈ 16.8, 取 16.9

os.makedirs(OUT_DIR, exist_ok=True)

np.random.seed(42)

# ── Color palette ──
C_ENTROPY   = "#1f77b4"
C_COSINE    = "#ff7f0e"
C_GNPS      = "#2ca02c"
C_NIST      = "#d62728"
C_POSITIVE  = "#2ca02c"
C_NEGATIVE  = "#d62728"
C_GREY      = "#7f7f7f"
C_BLUE      = "#1f77b4"
C_RED       = "#d62728"
C_PURPLE    = "#9467bd"

# Panel c: cosine 相似度 ≥ 该阈值视为"高相似"重叠（用于 high-sim overlap % 计算）
COSINE_OVERLAP_THR = 0.75

# =============================================================================
# 1. Global style – 与 plot_casmi_insilicon_tools_figure 一致
# =============================================================================

def set_style():
    """全局样式与 v1 其他图一致: Times New Roman 加粗 + 增大字号"""
    plt.rcParams.update({
        "font.family":        "Times New Roman",
        "font.size":          14,
        "font.weight":        "bold",
        "axes.labelweight":   "bold",
        "axes.titleweight":   "bold",
        "axes.titlesize":     14,
        "axes.labelsize":     13,
        "xtick.labelsize":    12,
        "ytick.labelsize":    12,
        "legend.fontsize":    11,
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
    if p_val < 0.0001:  return "****"
    elif p_val < 0.001: return "***"
    elif p_val < 0.01:  return "**"
    elif p_val < 0.05:  return "*"
    return ""


def _hide_spines(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


# =============================================================================
# 2. Data loading
# =============================================================================

def load_all_gnps_data():
    """读取 GNPS 全量清洗富集库 (ALL_GNPS_cleaned_enriched.csv, 98.5 万谱) 的
    唯一 InChIKey(k14) 与 Bemis-Murcko 骨架集合。
    解析与骨架计算结果缓存到 analysis/GNPS_deepmass/_cache/, 避免重复计算。"""
    os.makedirs(ALL_GNPS_CACHE, exist_ok=True)
    ik_cache = os.path.join(ALL_GNPS_CACHE, "all_gnps_inchikeys.pkl")
    sc_cache = os.path.join(ALL_GNPS_CACHE, "all_gnps_scaffolds.pkl")

    if os.path.exists(ik_cache):
        with open(ik_cache, "rb") as f:
            inchikeys = pickle.load(f)
        print(f"  ALL_GNPS InChIKeys 从缓存加载: {len(inchikeys):,}")
    else:
        print(f"  解析 ALL_GNPS_cleaned_enriched.csv...")
        df = pd.read_csv(ALL_GNPS_CSV, usecols=["InChIKey_smiles", "Smiles"], dtype=str)
        inchikeys = set()
        for v in df["InChIKey_smiles"].dropna():
            k = str(v).split("-")[0].upper()[:14]
            if len(k) == 14:
                inchikeys.add(k)
        with open(ik_cache, "wb") as f:
            pickle.dump(inchikeys, f, protocol=4)
        print(f"  唯一 InChIKey(k14): {len(inchikeys):,}")

    if os.path.exists(sc_cache):
        with open(sc_cache, "rb") as f:
            scaffolds = pickle.load(f)
        print(f"  ALL_GNPS scaffolds 从缓存加载: {len(scaffolds):,}")
    elif HAS_RDKIT:
        print(f"  计算 ALL_GNPS Bemis-Murcko scaffolds (唯一 SMILES 去重后)...")
        df = pd.read_csv(ALL_GNPS_CSV, usecols=["Smiles"], dtype=str)
        uniq_smi = set(s.strip() for s in df["Smiles"].dropna() if str(s).strip())

        def _get_scaff(smi):
            try:
                mol = Chem.MolFromSmiles(smi)
                if mol is None: return None
                sc = MurckoScaffold.GetScaffoldForMol(mol)
                if sc is None or sc.GetNumAtoms() == 0: return None
                return Chem.MolToSmiles(sc)
            except Exception:
                return None

        scaffolds = set()
        for i, smi in enumerate(uniq_smi):
            s = _get_scaff(smi)
            if s:
                scaffolds.add(s)
            if (i + 1) % 20000 == 0:
                print(f"    {i+1:,}/{len(uniq_smi):,} ...")
        with open(sc_cache, "wb") as f:
            pickle.dump(scaffolds, f, protocol=4)
        print(f"  ALL_GNPS scaffolds: {len(scaffolds):,}")
    else:
        scaffolds = set()

    return {"inchikeys": inchikeys, "scaffolds": scaffolds}


def load_data():
    print("Loading data...")

    df_overlap = pd.read_csv(OVERLAP_CSV)
    print(f"  overlap CSV: {df_overlap.shape}")

    df_dm = pd.read_csv(DM_RESULTS_CSV)
    print(f"  DeepMass results: {df_dm.shape}")

    df_pos = df_dm[df_dm['prediction'] == 1]
    gnps_pos_inchikeys = set()
    for v in df_pos['inchikey'].dropna().astype(str):
        k = str(v).split("-")[0].upper()[:14]
        if len(k) == 14:
            gnps_pos_inchikeys.add(k)

    all_gnps = load_all_gnps_data()
    allgnps_ik = all_gnps['inchikeys']

    gnps_only = gnps_pos_inchikeys - allgnps_ik
    allgnps_only = allgnps_ik - gnps_pos_inchikeys
    both = gnps_pos_inchikeys & allgnps_ik

    venn_stats = {
        'gnps_total': len(gnps_pos_inchikeys),
        'allgnps_total': len(allgnps_ik),
        'gnps_only': len(gnps_only),
        'allgnps_only': len(allgnps_only),
        'both': len(both),
    }

    entropy_high = (df_overlap['entropy_similarity'] > 0.75).sum()
    cosine_high = (df_overlap['cosine_similarity'] > 0.75).sum()
    n_ov = len(df_overlap)

    overlap_stats = {
        'n_total': n_ov,
        'entropy_high_n': entropy_high,
        'entropy_high_pct': entropy_high / n_ov * 100,
        'cosine_high_n': cosine_high,
        'cosine_high_pct': cosine_high / n_ov * 100,
    }

    # 动态分类统计（流程图 Step 5 / Output 用）
    class_stats = {
        'n_pos': int((df_dm['prediction'] == 1).sum()),
        'n_neg': int((df_dm['prediction'] == 0).sum()),
        'n_unknown': int((df_dm['prediction_label'] == 'Unknown').sum()),
    }

    # LR 训练统计（流程图 Step 4 用; 来自 lr_model.pkl）
    lr_stats = {}
    if os.path.exists(LR_MODEL_PKL):
        try:
            with open(LR_MODEL_PKL, 'rb') as f:
                lr_stats = pickle.load(f).get('stats', {})
        except Exception:
            lr_stats = {}

    return {
        'df_overlap': df_overlap,
        'df_dm': df_dm,
        'df_pos': df_pos,
        'all_gnps': all_gnps,
        'venn_stats': venn_stats,
        'overlap_stats': overlap_stats,
        'class_stats': class_stats,
        'lr_stats': lr_stats,
    }


def compute_scaffolds(data):
    """Compute Bemis-Murcko scaffolds: GNPS-pseudo 库 vs ALL_GNPS 全量库 (动态)."""
    if not HAS_RDKIT:
        data['venn_stats']['gnps_scaffolds'] = 0
        data['venn_stats']['allgnps_scaffolds'] = 0
        data['venn_stats']['shared_sc'] = 0
        data['venn_stats']['gnps_sc_only'] = 0
        data['venn_stats']['allgnps_sc_only'] = 0
        return data

    print("Computing scaffolds...")

    def _get_scaff(smi):
        try:
            mol = Chem.MolFromSmiles(smi)
            if mol is None: return None
            sc = MurckoScaffold.GetScaffoldForMol(mol)
            if sc is None or sc.GetNumAtoms() == 0: return None
            return Chem.MolToSmiles(sc)
        except:
            return None

    df_u = data['df_pos'].drop_duplicates(subset='inchikey')
    gnps_sc = set()
    for smi in df_u['smiles'].dropna():
        s = _get_scaff(smi)
        if s: gnps_sc.add(s)

    allgnps_sc = data['all_gnps']['scaffolds']
    shared_sc = gnps_sc & allgnps_sc
    print(f"  GNPS-pseudo scaffolds: {len(gnps_sc)}, ALL_GNPS scaffolds: {len(allgnps_sc)}, "
          f"Shared: {len(shared_sc)}")
    data['venn_stats']['gnps_scaffolds'] = len(gnps_sc)
    data['venn_stats']['allgnps_scaffolds'] = len(allgnps_sc)
    data['venn_stats']['shared_sc'] = len(shared_sc)
    data['venn_stats']['gnps_sc_only'] = len(gnps_sc - allgnps_sc)
    data['venn_stats']['allgnps_sc_only'] = len(allgnps_sc - gnps_sc)
    return data


# =============================================================================
# 3. Panel a – Workflow flowchart（数字动态化）
# =============================================================================

BOX_COLORS = {
    'input':   '#e8f5e9',
    'process': '#e3f2fd',
    'output':  '#fff3e0',
    'db':      '#fce4ec',
}


def draw_flow_box(ax, x, y, w, h, text, color_key, fontsize=9.5, bold=False):
    box = FancyBboxPatch((x - w/2, y - h/2), w, h,
                         boxstyle="round,pad=0.15",
                         facecolor=BOX_COLORS[color_key],
                         edgecolor='#888888', linewidth=0.8, zorder=2)
    ax.add_patch(box)
    weight = 'bold' if bold else 'normal'
    ax.text(x, y, text, ha='center', va='center', fontsize=fontsize,
            fontweight=weight, zorder=3)


def draw_arrow(ax, x1, y1, x2, y2):
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle='->', color='#666666', lw=1.0), zorder=1)


def build_panel_a(ax, data):
    """流程图（动态数字: 分类统计 + LR 训练统计）。"""
    cs = data['class_stats']
    lr = data['lr_stats']
    acc_txt = f"Accuracy: {lr['train_accuracy']*100:.1f}%" if lr.get('train_accuracy') else "Accuracy: N/A"
    n_tr = f"({lr['n_samples']:,} compounds)" if lr.get('n_samples') else ""

    ax.set_xlim(0, 10)
    ax.set_ylim(0, 12)
    ax.axis('off')

    cx = 5.0
    y = [11.2, 9.5, 7.8, 6.3, 4.8, 3.3, 1.8, 0.5]

    draw_flow_box(ax, cx, y[0], 4.0, 0.8,
                  "Input: 46,916 MS/MS spectra (MGF)\nGNPS Suspect List", 'input', fontsize=9.5)

    ax.text(1.0, y[1] + 0.6, "DeepMass\nStructureDB v1.1\n(200K+ structures)",
            ha='center', fontsize=9, style='italic', color='#888888')
    ax.text(9.0, y[4] + 0.5, f"CASMI 2022\nBenchmark\n{n_tr}",
            ha='center', fontsize=9, style='italic', color='#888888')

    draw_flow_box(ax, cx, y[1], 4.5, 0.9,
                  "Step 1: DeepMass 2.0 Structure Annotation\n"
                  "Formula Score + Structure Score → Consensus Score\n"
                  "Output: Top-1 candidate per spectrum", 'process', fontsize=9.5)
    draw_arrow(ax, cx, y[0] - 0.4, cx, y[1] + 0.45)

    draw_flow_box(ax, cx, y[3], 4.5, 0.9,
                  "Step 2: SpecSNR Computation\n"
                  "Signal = (S_target − μ) / max(1 − μ, ε)\n"
                  "Noise = Softmax-weighted structural risk", 'process', fontsize=9.5)
    draw_arrow(ax, cx, y[1] - 0.45, cx, y[3] + 0.45)

    draw_flow_box(ax, cx, y[4], 4.2, 0.8,
                  "Step 3: Structural Similarity to Suspect Neighbor\n"
                  "Morgan FP (r=2) Tanimoto similarity", 'process', fontsize=9.5)
    draw_arrow(ax, cx, y[3] - 0.45, cx, y[4] + 0.4)

    draw_flow_box(ax, cx, y[5], 4.2, 0.8,
                  f"Step 4: Logistic Regression Classifier\n"
                  f"Features: Structure Score + SpecSNR  |  {acc_txt}", 'process', fontsize=9.5)
    draw_arrow(ax, cx, y[4] - 0.4, cx, y[5] + 0.4)

    draw_flow_box(ax, cx, y[6], 4.5, 0.9,
                  f"Step 5: Reliability Classification\n"
                  f"Positive ({cs['n_pos']:,})  |  Negative ({cs['n_neg']:,})  |  Unknown ({cs['n_unknown']:,})",
                  'process', fontsize=9.5, bold=True)
    draw_arrow(ax, cx, y[5] - 0.4, cx, y[6] + 0.45)

    draw_flow_box(ax, cx, y[7], 3.8, 0.8,
                  f"Output: GNPS-pseudo.mgf\n{cs['n_pos']:,} high-confidence annotations",
                  'output', fontsize=9.5, bold=True)
    draw_arrow(ax, cx, y[6] - 0.45, cx, y[7] + 0.4)

    ax.set_title("GNPS DeepMass Annotation Workflow", fontsize=14, fontweight="bold", pad=6)


# =============================================================================
# 4. Panel b – Venn | Violin | Chemical space expansion（figure_gnps_pseudo_2 风格）
# =============================================================================

def _draw_venn(ax, l_label, l_total, r_label, r_total, shared, l_only, r_only, title):
    """绘制双圆韦恩图（左绿 GNPS / 右红 NIST）。"""
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.0)
    ax.set_aspect('equal')
    ax.axis('off')

    r = 0.24
    cl, cr, cy = 0.41, 0.59, 0.46

    ax.add_patch(Circle((cl, cy), r, facecolor=C_GNPS, edgecolor='#555555',
                        alpha=0.35, linewidth=1.2, zorder=1))
    ax.add_patch(Circle((cr, cy), r, facecolor=C_NIST, edgecolor='#555555',
                        alpha=0.35, linewidth=1.2, zorder=1))

    ax.text(cl - 0.17, cy + 0.31, f"{l_label}\n{l_total:,}",
            ha='center', va='center', fontsize=11, fontweight='bold', color=C_GNPS)
    ax.text(cr + 0.17, cy + 0.37, f"{r_label}\n{r_total:,}",
            ha='center', va='center', fontsize=11, fontweight='bold', color=C_NIST)
    ax.text((cl + cr) / 2, cy, f"{shared:,}",
            ha='center', va='center', fontsize=12, fontweight='bold', color='#333333')
    ax.text(cl - 0.14, cy - 0.31, f"Exclusive:\n{l_only:,}",
            ha='center', va='top', fontsize=10, fontweight='bold', color='#444444')
    ax.text(cr + 0.14, cy - 0.34, f"Exclusive:\n{r_only:,}",
            ha='center', va='top', fontsize=10, fontweight='bold', color='#444444')
    ax.set_title(title, fontsize=13, fontweight="bold")


def build_panel_b_combined(fig, gs, data):
    """两列布局（宽度与下方 Panel d 对齐）:
      左 = 谱相似度 Violin; 右(上下) = 化合物重叠韦恩图 + 骨架重叠韦恩图。
    gs: 1×2 GridSpec。"""
    venn_stats = data['venn_stats']
    df_overlap = data['df_overlap']
    overlap_stats = data['overlap_stats']

    # ── 左: Spectral Similarity Distribution (Violin) ──
    ax2 = fig.add_subplot(gs[0, 0])
    ev = df_overlap['entropy_similarity'].dropna().values
    cv = df_overlap['cosine_similarity'].dropna().values

    vp = ax2.violinplot([ev, cv], positions=[1, 2], showmeans=True,
                        showmedians=True, widths=0.5)
    for i, body in enumerate(vp['bodies']):
        body.set_facecolor([C_ENTROPY, C_COSINE][i])
        body.set_alpha(0.4)
        body.set_edgecolor('black')
        body.set_linewidth(1.0)
    for pn in ['cmeans', 'cmedians', 'cbars', 'cmins', 'cmaxes']:
        if pn in vp:
            vp[pn].set_color('black')
            vp[pn].set_linewidth(1.0)

    for i, (vals, pos) in enumerate(zip([ev, cv], [1, 2])):
        n_s = min(len(vals), 300)
        idx = np.random.choice(len(vals), n_s, replace=False) if len(vals) > n_s else range(len(vals))
        vs = vals[idx]
        jit = np.random.normal(0, 0.025, len(vs))
        ax2.scatter(np.full(len(vs), pos) + jit, vs, s=3, alpha=0.15,
                    color=[C_ENTROPY, C_COSINE][i], edgecolors='none', zorder=3)

    ax2.axhline(y=0.75, color='#444444', linestyle='--', linewidth=0.8, alpha=0.7)
    ax2.text(2.05, 0.77, 'Threshold: 0.75', fontsize=11, color='#444444',
             fontweight='bold', va='bottom')
    ax2.set_xticks([1, 2])
    ax2.set_xticklabels(['Entropy\nSimilarity', 'Cosine\nSimilarity'], fontsize=13, fontweight='bold')
    ax2.set_ylabel('Spectral Similarity Value', fontsize=13, fontweight='bold')
    ax2.set_ylim(-0.05, 1.12)
    ax2.set_xlim(0.45, 2.55)
    _hide_spines(ax2)
    ax2.set_title("Spectral Similarity Distribution", fontsize=14, fontweight="bold")

    # ── 右: 上 = 化合物重叠韦恩图; 下 = 骨架重叠韦恩图（对比基准: ALL_GNPS 全量库）──
    gs_v = GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[0, 1], hspace=0.40)
    ax_comp = fig.add_subplot(gs_v[0, 0])
    ax_scaf = fig.add_subplot(gs_v[1, 0])

    _draw_venn(ax_comp,
               "GNPS-Pseudo", venn_stats['gnps_total'],
               "GNPS-NoProp", venn_stats['allgnps_total'],
               venn_stats['both'], venn_stats['gnps_only'], venn_stats['allgnps_only'],
               "Compound Overlap")

    _draw_venn(ax_scaf,
               "GNPS-Pseudo", venn_stats.get('gnps_scaffolds', 0),
               "GNPS-NoProp", venn_stats.get('allgnps_scaffolds', 0),
               venn_stats.get('shared_sc', 0),
               venn_stats.get('gnps_sc_only', 0),
               venn_stats.get('allgnps_sc_only', 0),
               "Scaffold Overlap (Bemis-Murcko)")


# =============================================================================
# 5. Panel c – SpecSNR 阈值双 y 轴（figure_gnps_pseudo_2 风格, 数据动态）
# =============================================================================

def build_panel_c_dual_y(fig, spec, data):
    """x = SpecSNR 阈值; 左 y = 保留谱数 (log, 蓝); 右 y = cosine≥0.75 高相似重叠 % (红)。
    结构: 上部主图 + 下部动态数据表格 —— 主图+表格总高度 = Panel d 的网格高度。
    spec: 单个 SubplotSpec（拼图或独立导出均用同一实现）。"""
    df_dm = data['df_dm']
    df_overlap = data['df_overlap']

    dm_snr_map = df_dm.groupby('inchikey')['deepmass_snr'].first().to_dict()
    df_overlap = df_overlap.copy()
    df_overlap['deepmass_snr'] = df_overlap['gnps_inchikey'].map(dm_snr_map)

    T_ticks = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0]

    retained_counts = []
    overlap_percentages = []
    for t in T_ticks:
        retained_n = int((df_dm['deepmass_snr'] >= t).sum())
        retained_counts.append(retained_n)

        df_sub = df_overlap[df_overlap['deepmass_snr'] >= t]
        if len(df_sub) > 0:
            high_sim_pct = (df_sub['cosine_similarity'] >= COSINE_OVERLAP_THR).mean() * 100
        else:
            high_sim_pct = 0.0
        overlap_percentages.append(high_sim_pct)

    # ── 上部主图 + 下部表格（两行, 总高 = 单元格高度 = Panel d）──
    gs_c = GridSpecFromSubplotSpec(2, 1, subplot_spec=spec,
                                   height_ratios=[1.7, 1.2], hspace=0.22)
    ax = fig.add_subplot(gs_c[0, 0])
    ax_tbl = fig.add_subplot(gs_c[1, 0])
    ax_tbl.axis('off')

    ax2 = ax.twinx()

    l1, = ax.plot(T_ticks, retained_counts, 's-', color=C_BLUE, markersize=5.5,
                  linewidth=1.5, markerfacecolor='white', markeredgewidth=1.2,
                  label='Spectra retained (library size)')
    ax.set_yscale('log')
    ax.get_yaxis().set_major_formatter(matplotlib.ticker.LogFormatterMathtext())
    ax.set_ylim(5 * 10**1, 3 * 10**5)

    l2, = ax2.plot(T_ticks, overlap_percentages, 's-', color=C_RED, markersize=5.5,
                   linewidth=1.5, markerfacecolor='white', markeredgewidth=1.2,
                   label='High-similarity overlap (%)')
    ax2.set_ylim(0, 100)

    # 真实使用的 LR 决策阈值: score 取样本中位数时 prediction_probability=0.5 对应的 SNR
    # （决策边界: coef_s*z_s + coef_n*z_n + b = 0, z = (x-μ)/σ; 由 lr_model.pkl stats 反解）
    lr = data.get('lr_stats', {})
    if lr.get('coef_snr') and abs(lr['coef_snr']) > 1e-9:
        dm_s = data['df_dm']
        score_med = float(dm_s['deepmass_structural_score'].median())
        mu_s, sd_s = lr.get('score_mean', 0.0), lr.get('score_std', 1.0) or 1.0
        mu_n, sd_n = lr.get('snr_mean', 0.0), lr.get('snr_std', 1.0) or 1.0
        z_s = (score_med - mu_s) / sd_s
        z_n = -(lr['coef_score'] * z_s + lr['intercept']) / lr['coef_snr']
        snr_thr = mu_n + sd_n * z_n
    else:
        snr_thr = None

    if snr_thr is not None:
        ax.axvline(snr_thr, color='#7f1d1d', linestyle='--', linewidth=1.4,
                   alpha=0.85, zorder=3)
        ax.text(snr_thr, 3.2 * 10**4, f"Actual threshold\n(SNR = {snr_thr:.2f})",
                color='#7f1d1d', ha='center', va='bottom', fontsize=11, fontweight='bold',
                rotation=90 if snr_thr < 0.6 else 0)

        # 实际所选阈值位置在两条折线上的数值标注
        n_thr = int((df_dm['deepmass_snr'] >= snr_thr).sum())
        sub_thr = df_overlap[df_overlap['deepmass_snr'] >= snr_thr]
        pct_thr = ((sub_thr['cosine_similarity'] >= COSINE_OVERLAP_THR).mean() * 100
                   if len(sub_thr) > 0 else 0.0)

        ax.plot([snr_thr], [n_thr], 'o', ms=7, color=C_BLUE, mec='white', mew=1.0, zorder=4)
        ax.annotate(f"{n_thr:,}", xy=(snr_thr, n_thr), xytext=(snr_thr + 0.22, n_thr),
                    ha='left', va='center', fontsize=10.5, fontweight='bold', color=C_BLUE)

        ax2.plot([snr_thr], [pct_thr], 'o', ms=7, color=C_RED, mec='white', mew=1.0, zorder=4)
        ax2.annotate(f"{pct_thr:.1f}%", xy=(snr_thr, pct_thr), xytext=(snr_thr, pct_thr + 7),
                     ha='center', va='bottom', fontsize=10.5, fontweight='bold', color=C_RED)

    ax.set_xlim(-1.10, 3.0)
    ax2.set_xlim(-1.10, 3.0)

    ax.set_xlabel('SpecSNR confidence threshold', fontsize=14, fontweight='bold', labelpad=12)
    ax.set_ylabel('Number of spectra retained', fontsize=14, color=C_BLUE, fontweight='bold', labelpad=15)
    ax.tick_params(axis='y', labelcolor=C_BLUE, labelsize=11)
    ax2.set_ylabel('Cosine overlap (%)', fontsize=14, color=C_RED, fontweight='bold')
    ax2.tick_params(axis='y', labelcolor=C_RED, labelsize=11)

    ax.set_xticks(T_ticks)
    ax.tick_params(axis='x', labelsize=11)

    ax.legend([l1, l2], [l1.get_label(), l2.get_label()],
              loc='upper left', bbox_to_anchor=(0.02, 0.98), ncol=1,
              fontsize=11, frameon=True, facecolor='white', edgecolor='#cccccc', framealpha=0.9)

    ax.set_title("SpecSNR Threshold: Similarity vs Retention", fontsize=14, pad=12)
    ax.grid(True, alpha=0.15, linestyle='--')
    _hide_spines(ax)
    ax2.spines["top"].set_visible(False)

    # 动态数据表格（figure_gnps_pseudo_2 中为硬编码, 此处动态生成; 位于下部独立轴内）
    # 表格内文字字号与主图 label 字号一致 (14)
    cell_text = [
        ['Threshold'] + [f'{t:g}' for t in T_ticks],
        ['Spectra retained'] + [f'{n:,}' for n in retained_counts],
        [f'High-sim overlap\n(\u2265 {COSINE_OVERLAP_THR:g})'] + [f'{p:.1f}%' for p in overlap_percentages],
    ]
    col_widths = [0.30] + [0.10] * len(T_ticks)

    tb = ax_tbl.table(cellText=cell_text, colWidths=col_widths, loc='upper center',
                      bbox=[0.0, 0.02, 1.0, 0.92])
    tb.auto_set_font_size(False)
    tb.set_fontsize(14)

    for (row, col), cell in tb.get_celld().items():
        cell.set_text_props(fontname='Times New Roman', weight='bold', color='black')
        cell.set_text_props(ha='left' if col == 0 else 'center')


# =============================================================================
# 6. Panel d – Box plot + Density scatter
# =============================================================================

def build_box(ax, df_dm):
    """Box plot comparing structural_similarity across prediction groups."""
    df_v = df_dm[df_dm['prediction_label'] != 'Unknown'].copy()

    g1 = df_v['structural_similarity'].dropna().values
    g2 = df_v[df_v['prediction'] == 1]['structural_similarity'].dropna().values
    g3 = df_v[df_v['prediction'] == 0]['structural_similarity'].dropna().values

    groups = [g1, g2, g3]
    labels = [f'All\n(n={len(g1):,})', f'Positive\n(n={len(g2):,})', f'Negative\n(n={len(g3):,})']
    colors = [C_GREY, C_POSITIVE, C_NEGATIVE]

    bp = ax.boxplot(groups, patch_artist=True, widths=0.5,
                    medianprops=dict(color='black', linewidth=1.2),
                    flierprops=dict(marker='o', markersize=2, alpha=0.25))

    for patch, c in zip(bp['boxes'], colors):
        patch.set_facecolor(c)
        patch.set_alpha(0.45)
        patch.set_edgecolor('black')
        patch.set_linewidth(0.8)

    ax.set_xticklabels(labels, fontsize=11)
    ax.set_ylabel('Structural Similarity', fontsize=13)
    ax.set_title("Structural Similarity by Prediction", fontsize=14, fontweight="bold")

    pairs = [(0, 1, g1, g2), (0, 2, g1, g3), (1, 2, g2, g3)]
    y_max = max(max(g) for g in groups)
    yr = y_max * 1.15

    for i, (i1, i2, d1, d2) in enumerate(pairs):
        _, p = mannwhitneyu(d1, d2, alternative='two-sided')
        stars = _significance_stars(p)
        yp = yr + i * y_max * 0.09
        ax.plot([i1 + 1, i2 + 1], [yp, yp], 'k-', linewidth=0.8)
        ax.plot([i1 + 1, i1 + 1], [yp - y_max*0.02, yp], 'k-', linewidth=0.8)
        ax.plot([i2 + 1, i2 + 1], [yp - y_max*0.02, yp], 'k-', linewidth=0.8)
        ax.text((i1 + i2) / 2 + 1, yp + y_max*0.01, stars,
                ha='center', va='bottom', fontsize=13)

    ax.set_ylim(-0.02, yr + len(pairs) * y_max * 0.09 + y_max * 0.1)
    _hide_spines(ax)


def build_scatter(ax, df_dm):
    """Density scatter: prediction_score vs structural_similarity."""
    df_v = df_dm[df_dm['prediction_label'] != 'Unknown'].copy()
    x = df_v['prediction_score'].values
    y = df_v['structural_similarity'].values

    mask = ~(np.isnan(x) | np.isnan(y))
    xc, yc = x[mask], y[mask]

    # 淡灰→红 密度调色板（低密度淡灰, 高密度深红, 密度区分更明显）
    from matplotlib.colors import LinearSegmentedColormap
    grey_red = LinearSegmentedColormap.from_list("grey_red",
                                                 ["#f2f2f2", "#ff9d66", "#e8442e", "#8b0000"])
    hb = ax.hexbin(xc, yc, gridsize=60, cmap=grey_red, mincnt=1,
                   linewidths=0, alpha=0.95)
    cbar = plt.colorbar(hb, ax=ax, shrink=0.78)
    cbar.set_label('Count', fontsize=10)
    cbar.ax.tick_params(labelsize=9)

    ax.set_xlabel('Prediction Score', fontsize=13)
    ax.set_ylabel('Structural Similarity', fontsize=13)
    ax.set_title("Prediction Score vs Structural Similarity", fontsize=14, fontweight="bold")
    _hide_spines(ax)


# =============================================================================
# 7. Panel e – Spectrum–Structure Examples
# =============================================================================

def draw_structure(ax, smiles):
    """Draw molecule structure using RDKit."""
    if not HAS_RDKIT:
        ax.text(0.5, 0.5, 'RDKit N/A', ha='center', va='center', fontsize=10, transform=ax.transAxes)
        ax.axis('off')
        return

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        ax.text(0.5, 0.5, 'N/A', ha='center', va='center', fontsize=12, transform=ax.transAxes)
        ax.axis('off')
        return

    try:
        AllChem.Compute2DCoords(mol)
        drawer = rdMolDraw2D.MolDraw2DCairo(280, 180)
        opts = drawer.drawOptions()
        opts.bondLineWidth = 2.0
        opts.addStereoAnnotation = True
        opts.clearBackground = True
        drawer.DrawMolecule(mol)
        drawer.FinishDrawing()
        from matplotlib import image as mpimg
        ax.imshow(mpimg.imread(io.BytesIO(drawer.GetDrawingText()), format='png'))
    except:
        try:
            ax.imshow(Draw.MolToImage(mol, size=(280, 180)))
        except:
            ax.text(0.5, 0.5, 'Error', ha='center', va='center', fontsize=10, transform=ax.transAxes)
    ax.axis('off')


def draw_mirror(ax, gnps_peaks, nist_peaks, title="", gnps_label_right=False):
    """Mirror spectrum plot: GNPS up, NIST down. 字号与 Panel C label 一致 (14).
    gnps_label_right: 结构图内嵌于左上角时, 将 GNPS 标签移至右上角避免遮挡。"""
    if not gnps_peaks or not nist_peaks:
        ax.text(0.5, 0.5, 'No data', ha='center', va='center', fontsize=14, transform=ax.transAxes)
        return

    gmz = np.array([p[0] for p in gnps_peaks])
    gint = np.array([p[1] for p in gnps_peaks])
    nmz = np.array([p[0] for p in nist_peaks])
    nint = np.array([p[1] for p in nist_peaks])

    if gint.max() > 0: gint = gint / gint.max() * 100
    if nint.max() > 0: nint = nint / nint.max() * 100

    ax.vlines(gmz, 0, gint, colors=C_GNPS, linewidths=0.9, alpha=0.85)
    ax.vlines(nmz, 0, -nint, colors=C_NIST, linewidths=0.9, alpha=0.85)
    ax.axhline(y=0, color='black', linewidth=0.6)

    ax.set_xlabel('m/z', fontsize=14)
    ax.set_ylabel('Intensity (%)', fontsize=14)
    ax.set_title(title, fontsize=14, fontweight='bold')

    all_mz = np.concatenate([gmz, nmz])
    pad = (all_mz.max() - all_mz.min()) * 0.05 + 5
    ax.set_xlim(max(0, all_mz.min() - pad), all_mz.max() + pad)
    ax.set_ylim(-105, 105)
    ax.tick_params(labelsize=14)
    if gnps_label_right:
        ax.text(0.92, 0.94, 'GNPS', transform=ax.transAxes, fontsize=14,
                color=C_GNPS, va='top', ha='right', fontweight='bold')
    else:
        ax.text(0.02, 0.94, 'GNPS', transform=ax.transAxes, fontsize=14,
                color=C_GNPS, va='top', fontweight='bold')
    ax.text(0.02, 0.04, 'NIST', transform=ax.transAxes, fontsize=14, color=C_NIST, va='bottom', fontweight='bold')
    _hide_spines(ax)


def select_examples(df_overlap, df_dm, n=4):
    """Select n diverse high-quality spectrum matches (dynamic)."""
    dm_snr = df_dm.groupby('inchikey')['deepmass_snr'].first().reset_index()
    df_m = df_overlap.merge(dm_snr, left_on='gnps_inchikey', right_on='inchikey', how='left')

    df_h = df_m[(df_m['entropy_similarity'] > 0.7) & (df_m['cosine_similarity'] > 0.7)].copy()
    df_h['combined'] = df_h['entropy_similarity'] + df_h['cosine_similarity']
    df_h = df_h.sort_values('combined', ascending=False)

    selected = []
    seen = set()
    for _, row in df_h.iterrows():
        ik = row['gnps_inchikey']
        if ik in seen: continue
        selected.append(row)
        seen.add(ik)
        if len(selected) >= n: break

    sel_names = set(r['compound_name'] for r in selected)
    with open(OVERLAP_JSON, 'r') as f:
        od = json.load(f)

    lookup = {}
    for item in od:
        nm = item['compound_name']
        if nm in sel_names:
            lookup[nm] = {
                'gnps_peaks': item.get('gnps_peaks', []),
                'nist_peaks': item.get('nist_peaks', []),
                'nist_smiles': item.get('nist_smiles', ''),
                'nist_compound_name': item.get('nist_compound_name', ''),
            }

    for r in selected:
        r['spectra'] = lookup.get(r['compound_name'],
                                  {'gnps_peaks': [], 'nist_peaks': [], 'nist_smiles': '', 'nist_compound_name': ''})
    return selected


def draw_example_spectrum(ax_spec, ex, ax_text=None, structure_left=False):
    """绘制单个示例: mirror 谱（无 title）+ 化合物结构图内嵌右上角
    （structure_left=True 时内嵌左上角, 用于 panel e 最左侧第一张图）;
    指标文本 "Entropy: x | Cosine: x | SpecSNR: x" 置于子图下方 (ax_text)。
    全部字号与 Panel C label 一致 (14)。拼图与逐面板导出共用。"""
    sp = ex.get('spectra', {})

    draw_mirror(ax_spec, sp.get('gnps_peaks', []), sp.get('nist_peaks', []),
                title="", gnps_label_right=structure_left)

    if structure_left:
        ax_struct = ax_spec.inset_axes([0.02, 0.52, 0.28, 0.42])
    else:
        ax_struct = ax_spec.inset_axes([0.70, 0.52, 0.28, 0.42])
    draw_structure(ax_struct, sp.get('nist_smiles', ''))
    ax_struct.set_title('Structure', fontsize=14)

    ent = ex['entropy_similarity']
    cos = ex['cosine_similarity']
    snr = ex.get('deepmass_snr', float('nan'))

    txt = f"Entropy: {ent:.3f} | Cosine: {cos:.3f}"
    if pd.notna(snr):
        txt += f" | SpecSNR: {snr:.1f}"

    if ax_text is not None:
        ax_text.axis('off')
        ax_text.text(0.5, 0.5, txt, ha='center', va='center', fontsize=14,
                     fontweight='bold', color='#222222', transform=ax_text.transAxes)
    else:
        ax_spec.text(0.5, -0.12, txt, transform=ax_spec.transAxes,
                     ha='center', va='top', fontsize=14, fontweight='bold', color='#222222')


def build_panel_e(fig, subplot_spec, df_overlap, df_dm):
    """Panel e: 4 个示例 1 行 4 列, 每个 mirror 谱 + 结构图内嵌
    （最左侧第一张内嵌左上角, 其余右上角）, 指标文本在子图下方。"""
    examples = select_examples(df_overlap, df_dm, n=4)
    gs_e = GridSpecFromSubplotSpec(2, 4, subplot_spec=subplot_spec,
                                   height_ratios=[3.5, 0.5], hspace=0.18, wspace=0.22)

    for i, ex in enumerate(examples):
        ax_spec = fig.add_subplot(gs_e[0, i])
        ax_text = fig.add_subplot(gs_e[1, i])
        draw_example_spectrum(ax_spec, ex, ax_text=ax_text, structure_left=(i == 0))


# =============================================================================
# 8. 逐面板导出（figure_gnps_pseudo_2 风格: .tif LZW + .svg）
# =============================================================================

def save_figure(fig, base_filename):
    """保存 .tif + .svg。
    注: 本机 Pillow 12.0.0 的 tiff_lzw 压缩会触发进程级段错误, 故 tif 使用无压缩。"""
    tif_path = os.path.join(OUT_DIR, f"{base_filename}.tif")
    svg_path = os.path.join(OUT_DIR, f"{base_filename}.svg")
    fig.savefig(tif_path, dpi=DPI, format='tiff')
    fig.savefig(svg_path, format='svg')
    plt.close(fig)
    print(f"  Saved: {base_filename}.tif and .svg")


def export_panel_a(data):
    print("\nExporting panel_a_flowchart...")
    fig, ax = plt.subplots(figsize=(7.5, 8.5))
    build_panel_a(ax, data)
    plt.tight_layout()
    save_figure(fig, "panel_a_flowchart")


def export_panel_b_combined(data):
    print("\nExporting panel_b_combined...")
    fig = plt.figure(figsize=(11.0, 6.4))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.15], wspace=0.22,
                          left=0.07, right=0.97, top=0.90, bottom=0.10)
    build_panel_b_combined(fig, gs, data)
    save_figure(fig, "panel_b_combined")


def export_panel_c_dual_y(data):
    print("\nExporting panel_c_dual_y...")
    fig = plt.figure(figsize=(7.0, 6.8))
    gs = fig.add_gridspec(1, 1, left=0.14, right=0.90, top=0.94, bottom=0.06)
    build_panel_c_dual_y(fig, gs[0], data)
    save_figure(fig, "panel_c_dual_y")


def export_panel_d1_box(df_dm):
    print("\nExporting panel_d1_box...")
    fig, ax = plt.subplots(figsize=(4.2, 5.8))
    build_box(ax, df_dm)
    plt.tight_layout()
    save_figure(fig, "panel_d1_box")


def export_panel_d2_scatter(df_dm):
    print("\nExporting panel_d2_scatter...")
    fig, ax = plt.subplots(figsize=(7.0, 5.8))
    build_scatter(ax, df_dm)
    plt.tight_layout()
    save_figure(fig, "panel_d2_scatter")


def export_panel_e_examples(df_overlap, df_dm):
    """逐示例导出 4 张 mirror 谱图（figure_gnps_pseudo_2 风格, SNR 动态;
    第一张结构图内嵌左上角, 其余右上角）。"""
    print("\nExporting panel_e_example_1..4...")
    examples = select_examples(df_overlap, df_dm, n=4)

    for idx, ex in enumerate(examples):
        fig = plt.figure(figsize=(9.5, 3.4))
        gs = fig.add_gridspec(2, 1, height_ratios=[3.5, 0.5], hspace=0.18,
                              left=0.06, right=0.99, top=0.95, bottom=0.05)
        ax_spec = fig.add_subplot(gs[0, 0])
        ax_text = fig.add_subplot(gs[1, 0])
        draw_example_spectrum(ax_spec, ex, ax_text=ax_text, structure_left=(idx == 0))

        save_figure(fig, f"panel_e_example_{idx+1}")


# =============================================================================
# 9. 拼图（宽度 17.5, 字号体系与 plot_casmi_insilicon_tools_figure 一致）
# =============================================================================

def build_figure(data):
    """3 行布局: Row0 a|b, Row1 c|d, Row2 e (整宽)."""
    print("Building figure...")

    fig = plt.figure(figsize=(FIG_WIDTH, FIG_HEIGHT), facecolor="white")

    gs = GridSpec(3, 2, figure=fig,
                  left=0.035, right=0.99, bottom=0.03, top=0.98,
                  hspace=0.28, wspace=0.22,
                  # Row0 (Panel a|b) 与 Row2 (Panel e) 上下宽度缩至原来的 65%
                  height_ratios=[0.65, 1.0, 0.65 * 1.05],
                  width_ratios=[1, 1])

    # ── Row 0, Col 0: Panel a (flowchart) ──
    ax_a = fig.add_subplot(gs[0, 0])
    build_panel_a(ax_a, data)

    # ── Row 0, Col 1: Panel b（Violin | 双韦恩图, 宽度与下方 Panel d 对齐）──
    gs_b = GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[0, 1],
                                   width_ratios=[1.0, 1.15], wspace=0.22)
    build_panel_b_combined(fig, gs_b, data)

    # ── Row 1, Col 0: Panel c (SNR 阈值双轴 + 表格, 总高 = Panel d) ──
    build_panel_c_dual_y(fig, gs[1, 0], data)

    # ── Row 1, Col 1: Panel d (box + scatter) ──
    gs_d = GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[1, 1],
                                   width_ratios=[1, 1.15], wspace=0.32)
    ax_box = fig.add_subplot(gs_d[0, 0])
    ax_scatter = fig.add_subplot(gs_d[0, 1])

    build_box(ax_box, data['df_dm'])
    build_scatter(ax_scatter, data['df_dm'])

    # ── Row 2, full width: Panel e (4 examples) ──
    build_panel_e(fig, gs[2, :], data['df_overlap'], data['df_dm'])

    return fig


def main():
    print("=" * 60)
    print("GNPS-pseudo Multi-Panel Figure Generator (v2: pseudo_2 风格)")
    print("=" * 60)

    data = load_data()
    data = compute_scaffolds(data)

    # ── 逐面板导出（tif + svg）──
    print("\nExporting individual panels...")
    export_panel_a(data)
    export_panel_b_combined(data)
    export_panel_c_dual_y(data)
    export_panel_d1_box(data['df_dm'])
    export_panel_d2_scatter(data['df_dm'])
    export_panel_e_examples(data['df_overlap'], data['df_dm'])

    # ── 拼图（pdf + png, 17.5 in 宽）──
    fig = build_figure(data)

    print("Saving stitched figure...")
    for fmt, fpath in [("PDF", os.path.join(OUT_DIR, "Figure_GNPS_pseudo.pdf")),
                       ("PNG", os.path.join(OUT_DIR, "Figure_GNPS_pseudo.png"))]:
        try:
            fig.savefig(fpath, dpi=DPI, facecolor='white', edgecolor='none')
            print(f"  {fmt}: {fpath}")
        except PermissionError:
            print(f"  {fmt}: permission denied (file locked), skipping.")
    plt.close(fig)
    print("Done!")


if __name__ == "__main__":
    main()
