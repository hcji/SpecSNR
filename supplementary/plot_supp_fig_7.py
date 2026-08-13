"""
plot_supp_fig_7.py
===================
Supplementary Figure 7: Background weighting matters — full SNR (with
Tanimoto distances) versus SNR without background weighting.

Layout: 2 rows × 2 columns (v1 三工具)
  a — Violin: DeepMass      b — Violin: MetFrag
  c — Violin: SIRIUS        d — Violin: MetFrag
  e — Violin: MS-FINDER     f — Bar chart: Spearman rho summary

Each violin panel: Tanimoto bins (0.1) × SNR variant (full vs uniform).

Data: D:/MassSNR/data/CASMI/converted/<method>/
      D:/MassSNR/data/CASMI/all_casmi.mgf
"""

import os, sys, csv, warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from scipy import stats

warnings.filterwarnings("ignore")

# ═══════════════════════════════════════════════════════════════════════════
# 0. Paths & configuration
# ═══════════════════════════════════════════════════════════════════════════

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.dirname(SCRIPT_DIR)
CASMI_DIR = os.path.join(BASE_DIR, "data", "CASMI")
MGF_PATH = os.path.join(CASMI_DIR, "all_casmi.mgf")
OUTPUT_PDF = os.path.join(SCRIPT_DIR, "plot_supp_fig_7.pdf")
OUTPUT_PNG = os.path.join(SCRIPT_DIR, "plot_supp_fig_7.png")

sys.path.insert(0, BASE_DIR)
from mass_snr._core import weighted_sem_snr as _compute_snr
from mass_snr._fingerprint import smiles_to_fp, tanimoto_similarity

SNR_GAMMA = 2.0
SNR_ALPHA = 10.0
SNR_MAX = 1000.0

# Tanimoto bins for violin plots
T_BINS = np.arange(0.0, 1.05, 0.1)
T_BIN_LABELS = [f"[{T_BINS[i]:.1f}, {T_BINS[i+1]:.1f})"
                for i in range(len(T_BINS) - 1)]

# Methods to show (directory names, in display order)
METHODS = ["deepmass_1", "metfrag_1", "sirius_1"]
METHOD_LABELS = {
    "deepmass_1": "DeepMass 2.0",
    "metfrag_1":  "MetFrag 2.5",
    "sirius_1":   "SIRIUS 5.8",
}
METHOD_COLORS = {
    "deepmass_1": "#ff7f0e",
    "metfrag_1":  "#d62728",
    "sirius_1":   "#8c564b",
}

# ═══════════════════════════════════════════════════════════════════════════
# 1. Global matplotlib style
# ═══════════════════════════════════════════════════════════════════════════

plt.rcParams.update({
    "font.family":        "sans-serif",
    "font.sans-serif":    ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size":          7,
    "axes.titlesize":     9,
    "axes.labelsize":     7.5,
    "xtick.labelsize":    6,
    "ytick.labelsize":    6.5,
    "legend.fontsize":    6,
    "figure.dpi":         300,
    "savefig.dpi":        300,
    "savefig.bbox":       "tight",
    "savefig.pad_inches": 0.05,
    "axes.linewidth":     0.7,
    "xtick.major.width":  0.5,
    "ytick.major.width":  0.5,
    "xtick.major.size":   2.5,
    "ytick.major.size":   2.5,
})


def add_panel_label(ax, label, x=-0.10, y=1.03):
    ax.text(x, y, label, transform=ax.transAxes,
            fontsize=11, fontweight="bold", ha="left", va="top")


# ═══════════════════════════════════════════════════════════════════════════
# 2. Data computation  (generalised for any method)
# ═══════════════════════════════════════════════════════════════════════════

def compute_challenge_data(method_dir_name):
    """For each challenge of *method_dir_name*, compute score, rank,
    Tanimoto(correct, top-1), SNR (uniform), SNR (full)."""

    method_dir = os.path.join(CASMI_DIR, "converted", method_dir_name)

    # -- parse MGF --
    challenges = {}
    with open(MGF_PATH, "r", encoding="utf-8") as f:
        current_name = None
        current_data = {}
        for line in f:
            line = line.strip()
            if line.startswith("COMPOUND_NAME="):
                current_name = line.split("=", 1)[1]
                current_data = {}
            elif line.startswith("SMILES=") and current_name:
                current_data["smiles"] = line.split("=", 1)[1]
            elif line.startswith("INCHIKEY=") and current_name:
                current_data["inchikey"] = line.split("=", 1)[1]
            elif line.startswith("END IONS") and current_name:
                challenges[current_name] = current_data
                current_name = None

    # -- fingerprint cache --
    all_smiles = set()
    for ch_data in challenges.values():
        s = ch_data.get("smiles", "")
        if s:
            all_smiles.add(s)
    for ch_name in challenges:
        csv_path = os.path.join(method_dir, f"{ch_name}.csv")
        if not os.path.exists(csv_path):
            continue
        with open(csv_path, "r", encoding="utf-8") as f:
            reader = csv.reader(f); next(reader, None)
            for row in reader:
                if len(row) > 3 and row[3].strip():
                    all_smiles.add(row[3].strip())

    fp_cache = {}
    for smi in all_smiles:
        try:
            fp_cache[smi] = smiles_to_fp(smi)
        except Exception:
            pass

    # -- per-challenge metrics --
    rows = []
    for ch_name in sorted(challenges.keys(),
                          key=lambda x: int(x.split("_")[-1])):
        ch_data = challenges[ch_name]
        true_ik = ch_data.get("inchikey", "")
        if not true_ik:
            continue
        csv_path = os.path.join(method_dir, f"{ch_name}.csv")
        if not os.path.exists(csv_path):
            continue
        candidates = []
        with open(csv_path, "r", encoding="utf-8") as f:
            reader = csv.reader(f); next(reader, None)
            for row in reader:
                if len(row) < 8:
                    continue
                candidates.append({
                    "smiles":   row[3].strip(),
                    "inchikey": row[4].strip(),
                    "score":    float(row[7]) if row[7] else float("nan"),
                })
        if len(candidates) < 2:
            continue
        true_prefix = true_ik[:14].upper()
        correct_idx = None
        for i, c in enumerate(candidates):
            if c["inchikey"][:14].upper() == true_prefix:
                correct_idx = i; break
        if correct_idx is None:
            continue

        n = len(candidates)
        scores = np.array([c["score"] for c in candidates], dtype=np.float64)
        scores[np.isnan(scores)] = -np.inf
        sorted_order = np.argsort(-scores)
        rank = int(np.where(sorted_order == correct_idx)[0][0] + 1)
        correct_val = int(rank == 1)

        top1_idx = sorted_order[0]
        tanimoto = np.nan
        fp_c = fp_cache.get(candidates[correct_idx]["smiles"])
        fp_t = fp_cache.get(candidates[top1_idx]["smiles"])
        if fp_c is not None and fp_t is not None:
            tanimoto = float(tanimoto_similarity(fp_c, fp_t))

        bg_mask = np.ones(n, dtype=bool)
        bg_mask[correct_idx] = False
        bg_scores = scores[bg_mask]
        ref_fp = fp_cache.get(candidates[correct_idx]["smiles"])

        if ref_fp is not None and np.sum(bg_mask) > 0:
            bg_dists = np.zeros(np.sum(bg_mask), dtype=np.float64)
            for k, j in enumerate(np.where(bg_mask)[0]):
                fp_j = fp_cache.get(candidates[j]["smiles"])
                if fp_j is not None:
                    inter = float(np.dot(ref_fp, fp_j))
                    union = float(np.sum(ref_fp) + np.sum(fp_j) - inter)
                    bg_dists[k] = 1.0 - (inter / union) if union > 0 else 1.0
                else:
                    bg_dists[k] = 1.0 - max(0, min(1, float(scores[j])))
        else:
            bg_dists = np.clip(1.0 - np.maximum(bg_scores, 0.0), 0.0, 1.0)

        snr_val = np.nan
        snr_uniform_val = np.nan
        if np.sum(bg_mask) > 0:
            fm = np.isfinite(bg_scores)
            if np.sum(fm) > 0:
                try:
                    r = _compute_snr(
                        s_target=float(scores[correct_idx]),
                        background_scores=bg_scores[fm],
                        background_distances=bg_dists[fm],
                        gamma=SNR_GAMMA, alpha=SNR_ALPHA, snr_max=SNR_MAX)
                    snr_val = float(r["snr"])
                except Exception:
                    pass
                try:
                    r = _compute_snr(
                        s_target=float(scores[correct_idx]),
                        background_scores=bg_scores[fm],
                        background_distances=np.ones(np.sum(fm)),
                        gamma=SNR_GAMMA, alpha=SNR_ALPHA, snr_max=SNR_MAX)
                    snr_uniform_val = float(r["snr"])
                except Exception:
                    pass

        rows.append({
            "challenge":    ch_name,
            "correct":      correct_val,
            "rank":         rank,
            "score":        float(scores[correct_idx]),
            "tanimoto":     tanimoto,
            "snr":          snr_val,
            "snr_uniform":  snr_uniform_val,
        })

    df = pd.DataFrame(rows)
    for col in ["snr", "snr_uniform"]:
        df[f"{col}_plot"] = np.where(
            df[col].notna() & (df[col] > -1),
            np.log10(1 + df[col].clip(upper=SNR_MAX)),
            np.nan)
    df["delta_snr"] = df["snr_plot"] - df["snr_uniform_plot"]
    return df


# ═══════════════════════════════════════════════════════════════════════════
# 3. Panel drawing
# ═══════════════════════════════════════════════════════════════════════════

def panel_violin_by_tanimoto(ax, df, method_label):
    """Violin plot: Tanimoto bins (0.1) × SNR variant (full vs uniform).
    Uses log10(1+SNR) values.  Only bins with >= 3 points are shown."""

    sub = df[df["tanimoto"].notna() &
             df["snr_plot"].notna() &
             df["snr_uniform_plot"].notna()].copy()
    if len(sub) < 5:
        ax.text(0.5, 0.5, "Insufficient data", transform=ax.transAxes,
                ha="center", va="center")
        return

    # Assign bin index
    sub["t_bin_idx"] = pd.cut(sub["tanimoto"], bins=T_BINS,
                              labels=False, include_lowest=True)

    active_bins = []
    for bi in range(len(T_BIN_LABELS)):
        bd = sub[sub["t_bin_idx"] == bi]
        if len(bd) >= 3:
            active_bins.append(bi)

    if not active_bins:
        ax.text(0.5, 0.5, "No bins with >= 3 points",
                transform=ax.transAxes, ha="center", va="center")
        return

    n_bins = len(active_bins)
    positions = []
    for bi_idx, bi in enumerate(active_bins):
        base = bi_idx * 2.8
        positions.append(base)       # uniform (left)
        positions.append(base + 1)   # full (right)
    positions = np.array(positions)

    max_snr = 0
    for bi_idx, bi in enumerate(active_bins):
        bd = sub[sub["t_bin_idx"] == bi]
        base = bi_idx * 2.8

        for vi, (col, color) in enumerate([
            ("snr_uniform_plot", "#1f77b4"),
            ("snr_plot",         "#d62728"),
        ]):
            vals = bd[col].dropna().values
            if len(vals) < 3:
                continue
            max_snr = max(max_snr, vals.max())
            pos = base + vi
            vp = ax.violinplot(vals, positions=[pos], showmeans=False,
                               showmedians=True, showextrema=True, widths=0.8)
            for body in vp["bodies"]:
                body.set_facecolor(color); body.set_alpha(0.45)
                body.set_edgecolor(color); body.set_linewidth(0.5)
            for pn in ("cbars", "cmins", "cmaxes", "cmedians"):
                if pn in vp:
                    vp[pn].set_color(color); vp[pn].set_linewidth(0.6)

        # Sample count
        ax.text(base + 0.5, -0.12,
                f"n={len(bd)}", ha="center", va="top",
                fontsize=5, color="#555555",
                transform=ax.get_xaxis_transform())

    # X-axis labels: Tanimoto bin ranges
    tick_pos = [bi_idx * 2.8 + 0.5 for bi_idx in range(n_bins)]
    tick_labs = []
    for bi in active_bins:
        lo = T_BINS[bi]; hi = T_BINS[bi + 1]
        tick_labs.append(f"[{lo:.1f},{hi:.1f})")
    ax.set_xticks(tick_pos)
    ax.set_xticklabels(tick_labs, fontsize=6, rotation=30, ha="right")
    ax.set_xlim(-0.8, positions[-1] + 0.8)

    ax.set_ylabel("log10(1 + SNR)")
    ax.set_ylim(-0.15, max_snr * 1.12)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Legend
    from matplotlib.patches import Patch
    legend_els = [
        Patch(facecolor="#1f77b4", alpha=0.45, label="SNR (uniform)"),
        Patch(facecolor="#d62728", alpha=0.45, label="SNR (full)"),
    ]
    ax.legend(handles=legend_els, loc="upper left", fontsize=6,
              frameon=True, facecolor="white", edgecolor="#cccccc",
              framealpha=0.85)


def panel_f_summary_bars(ax, all_data):
    """Grouped bar chart: Spearman rho (Tanimoto vs SNR) per method,
    comparing SNR (full) vs SNR (uniform).  Incorrect cases only."""

    methods_w_data = []
    rho_full = []
    rho_uniform = []

    for method in METHODS:
        if method not in all_data:
            continue
        df = all_data[method]
        inc = df[(df["correct"] == 0) &
                 df["tanimoto"].notna()].copy()
        if len(inc) < 10:
            continue
        rf, _ = stats.spearmanr(inc["tanimoto"], inc["snr_plot"])
        ru, _ = stats.spearmanr(inc["tanimoto"], inc["snr_uniform_plot"])
        if np.isnan(rf) or np.isnan(ru):
            continue
        methods_w_data.append(method)
        rho_full.append(rf)
        rho_uniform.append(ru)

    if not methods_w_data:
        ax.text(0.5, 0.5, "Insufficient data", transform=ax.transAxes,
                ha="center", va="center")
        return

    n = len(methods_w_data)
    x = np.arange(n)
    w = 0.35

    bars1 = ax.bar(x - w/2, rho_full, w, color="#d62728", edgecolor="white",
                   linewidth=0.4, label="SNR (full)")
    bars2 = ax.bar(x + w/2, rho_uniform, w, color="#1f77b4", edgecolor="white",
                   linewidth=0.4, label="SNR (uniform)")

    for bar, val in zip(bars1, rho_full):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f"{val:.3f}", ha="center", va="bottom",
                fontsize=6, fontweight="bold", color="#d62728")
    for bar, val in zip(bars2, rho_uniform):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f"{val:.3f}", ha="center", va="bottom",
                fontsize=6, fontweight="bold", color="#1f77b4")

    ax.set_xticks(x)
    ax.set_xticklabels([METHOD_LABELS.get(m, m) for m in methods_w_data],
                       fontsize=6.5, rotation=15, ha="right")
    ax.set_ylabel("Spearman rho  (Tanimoto vs SNR, incorrect)")
    ax.set_ylim(0, max(max(rho_full), max(rho_uniform)) * 1.15)
    ax.legend(loc="upper right", fontsize=6, frameon=True,
              facecolor="white", edgecolor="#cccccc", framealpha=0.85)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


# ═══════════════════════════════════════════════════════════════════════════
# 4. Main
# ═══════════════════════════════════════════════════════════════════════════

def main():
    print("=" * 60)
    print("MassSNR — Supplementary Figure 7")
    print("Background Weighting: SNR (full) vs SNR (uniform)")
    print("=" * 60)

    # -- Compute data for all 5 methods --
    all_data = {}
    print("\nComputing metrics ...")
    for method in METHODS:
        print(f"  {method} ...", end=" ", flush=True)
        df = compute_challenge_data(method)
        all_data[method] = df
        n = len(df)
        n_corr = df["correct"].sum()
        inc = df[df["correct"] == 0]
        if len(inc) >= 10:
            rf, _ = stats.spearmanr(inc["tanimoto"].dropna(),
                                     inc["snr_plot"].dropna())
            ru, _ = stats.spearmanr(inc["tanimoto"].dropna(),
                                     inc["snr_uniform_plot"].dropna())
            print(f"{n} challenges, {n_corr} correct | "
                  f"rho(full)={rf:+.3f}, rho(uniform)={ru:+.3f}")
        else:
            print(f"{n} challenges, {n_corr} correct")

    # -- Build figure: 3 rows × 2 columns --
    print("\nBuilding figure ...")
    fig = plt.figure(figsize=(14, 15), facecolor="white")

    gs = GridSpec(2, 2, figure=fig,
                  left=0.05, right=0.98, bottom=0.04, top=0.97,
                  hspace=0.42, wspace=0.28)

    panel_labels = ["a", "b", "c", "d"]
    panel_methods = ["deepmass_1", "metfrag_1", "sirius_1"]

    for idx, method in enumerate(panel_methods):
        row, col = divmod(idx, 2)
        ax = fig.add_subplot(gs[row, col])
        df = all_data.get(method)
        if df is not None:
            panel_violin_by_tanimoto(ax, df, method)
            label = METHOD_LABELS.get(method, method)
            n = len(df)
            ax.set_title(f"{label}  (n={n})",
                         fontsize=9, fontweight="bold", loc="center", pad=2)
        add_panel_label(ax, panel_labels[idx])

    # Panel d: Summary bar chart
    ax_f = fig.add_subplot(gs[1, 1])
    panel_f_summary_bars(ax_f, all_data)
    ax_f.set_title("Spearman rho: Tanimoto vs SNR (incorrect cases)",
                   fontsize=9, fontweight="bold", loc="center", pad=2)
    add_panel_label(ax_f, "d")

    print(f"\nSaving -> {OUTPUT_PDF}")
    fig.savefig(OUTPUT_PDF, format="pdf")
    fig.savefig(OUTPUT_PNG, format="png")
    print(f"Saving -> {OUTPUT_PNG}")
    print("\nDone - plot_supp_fig_7.pdf + plot_supp_fig_7.png")
    print("=" * 60)


if __name__ == "__main__":
    main()
