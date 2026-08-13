"""
plot_supp_fig_5.py
===================
Supplementary Figure 5: Impact of library size (number of candidates)
on SNR effectiveness, using MassSpecGym ±5 Da data.

Layout: 2 rows × 2 columns
  a — Accuracy vs candidate count bins, stratified by SNR tertile
  b — ΔAUC (Score+SNR − Score Only) vs candidate count bins, per method
  c — ROC curves: small vs large candidate pool (entropy)
  d — AUC bar chart: Score Only vs Score+SNR across candidate count bins

Key message: SNR's benefit grows as the candidate pool becomes larger.

Data: scripts/output/MassSpecGym_Matching/benchmark_5Da.csv
"""

import os, sys, warnings
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (roc_auc_score, roc_curve)

warnings.filterwarnings("ignore")

# ═══════════════════════════════════════════════════════════════════════════
# 0. Paths & configuration
# ═══════════════════════════════════════════════════════════════════════════

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.dirname(SCRIPT_DIR)
CSV_PATH = os.path.join(BASE_DIR, "analysis", "MassSpecGym_Matching",
                        "benchmark_5Da.csv")
OUTPUT_PDF = os.path.join(SCRIPT_DIR, "plot_supp_fig_5.pdf")
OUTPUT_PNG = os.path.join(SCRIPT_DIR, "plot_supp_fig_5.png")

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
SNR_THRESHOLD = 10
SNR_TIER_COLORS = {"High SNR": "#d62728", "Mid SNR": "#7f7f7f", "Low SNR": "#1f77b4"}

# Candidate count bins (based on 5 Da data distribution)
CAND_BINS = [0, 100, 500, 1000, 2000, 5000]
CAND_LABELS = ["<100", "100–500", "500–1k", "1k–2k", "2k+"]

# ═══════════════════════════════════════════════════════════════════════════
# 1. Global matplotlib style
# ═══════════════════════════════════════════════════════════════════════════

plt.rcParams.update({
    "font.family":        "sans-serif",
    "font.sans-serif":    ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size":          7,
    "axes.titlesize":     9,
    "axes.labelsize":     7.5,
    "xtick.labelsize":    6.5,
    "ytick.labelsize":    6.5,
    "legend.fontsize":    5.5,
    "figure.dpi":         300,
    "savefig.dpi":        300,
    "savefig.bbox":       "tight",
    "savefig.pad_inches": 0.05,
    "axes.linewidth":     0.8,
    "xtick.major.width":  0.6,
    "ytick.major.width":  0.6,
    "xtick.major.size":   3,
    "ytick.major.size":   3,
    "legend.frameon":     False,
})


def add_panel_label(ax, label, x=-0.10, y=1.03):
    ax.text(x, y, label, transform=ax.transAxes,
            fontsize=11, fontweight="bold", ha="left", va="top")


# ═══════════════════════════════════════════════════════════════════════════
# 2. Data loading
# ═══════════════════════════════════════════════════════════════════════════

def read_and_reshape(csv_path):
    """Read benchmark CSV → long-format DataFrame with derived columns."""
    df = pd.read_csv(csv_path)
    dist_cols = [c for c in df.columns if c.endswith("_dist")]
    methods = sorted(set(c.replace("_dist", "") for c in dist_cols))
    methods = [m for m in methods if m in PALETTE]

    records = []
    for m in methods:
        for _, row in df.iterrows():
            snr_val = row[f"{m}_snr"]
            snr_plot = np.nan
            try:
                sv = float(snr_val)
                if sv > -1:
                    snr_plot = np.log10(1 + min(sv, 1000))
            except (ValueError, TypeError):
                pass
            records.append({
                "method":       m,
                "match_score":  row[f"{m}_dist"],
                "rank":         row[f"{m}_rank"],
                "snr":          snr_val,
                "snr_plot":     snr_plot,
                "correct":      int(row[f"{m}_rank"] == 1),
                "num_candidates": row["num_candidates"],
            })

    long_df = pd.DataFrame(records)
    # Map numeric snr to float
    long_df["snr"] = pd.to_numeric(long_df["snr"], errors="coerce")

    # SNR tertile (fixed boundaries)
    long_df["snr_tertile"] = pd.cut(
        long_df["snr"], bins=[0, 5, 100, 1000],
        labels=["Low SNR", "Mid SNR", "High SNR"],
        include_lowest=True
    )

    # Candidate count bins
    long_df["cand_bin"] = pd.cut(
        long_df["num_candidates"], bins=CAND_BINS,
        labels=CAND_LABELS, include_lowest=True
    )

    return long_df, methods


# ═══════════════════════════════════════════════════════════════════════════
# 3. LR helpers
# ═══════════════════════════════════════════════════════════════════════════

def _run_lr_cv(X, y, n_splits=5, seed=42):
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    y_true_all, y_prob_all = [], []
    for train_idx, val_idx in skf.split(X, y):
        X_train, X_val = X[train_idx], X[val_idx]
        y_train = y[train_idx]
        scaler = StandardScaler()
        X_train_s = scaler.fit_transform(X_train)
        X_val_s = scaler.transform(X_val)
        model = LogisticRegression(solver="lbfgs", max_iter=5000, random_state=seed)
        model.fit(X_train_s, y_train)
        y_prob = model.predict_proba(X_val_s)[:, 1]
        y_true_all.extend(y[val_idx])
        y_prob_all.extend(y_prob)
    return np.array(y_true_all), np.array(y_prob_all)


def _bootstrap_roc(y_true, y_prob, n_boot=200, seed=42):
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
    return base_fpr, np.mean(tprs, axis=0), \
        np.percentile(tprs, 2.5, axis=0), np.percentile(tprs, 97.5, axis=0)


# ═══════════════════════════════════════════════════════════════════════════
# 4. Panel drawing functions
# ═══════════════════════════════════════════════════════════════════════════

def panel_a_accuracy_by_candbin(ax, long_df):
    """Accuracy vs candidate count bin, stratified by SNR tertile (entropy)."""

    sub = long_df[(long_df["method"] == "entropy") &
                  long_df["cand_bin"].notna() &
                  long_df["snr_tertile"].notna()].copy()
    if sub.empty:
        return

    tiers = ["High SNR", "Mid SNR", "Low SNR"]

    for tier in tiers:
        accs, cl, ch = [], [], []
        for label in CAND_LABELS:
            sq = sub[(sub["cand_bin"] == label) & (sub["snr_tertile"] == tier)]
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
            x = np.arange(len(CAND_LABELS))
            ax.plot(x[mask], accs_arr[mask],
                    color=SNR_TIER_COLORS[tier], linewidth=1.5, marker="o",
                    markersize=5, label=tier)
            ax.fill_between(x[mask], np.array(cl)[mask], np.array(ch)[mask],
                            color=SNR_TIER_COLORS[tier], alpha=0.12)

    ax.set_xticks(range(len(CAND_LABELS)))
    ax.set_xticklabels(CAND_LABELS, fontsize=7)
    ax.set_xlabel("Number of Candidates")
    ax.set_ylabel("Accuracy (%)")
    ax.legend(loc="lower left", fontsize=5.5, frameon=True,
              facecolor="white", edgecolor="#cccccc", framealpha=0.85)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def panel_b_delta_auc(ax, long_df):
    """ΔAUC (Score+SNR − Score Only) vs candidate count bin, per method."""

    methods_to_show = ["entropy", "cosine", "euclidean", "jaccard",
                       "manhattan", "chebyshev", "fidelity"]

    for method in methods_to_show:
        deltas = []
        for label in CAND_LABELS:
            sub = long_df[(long_df["method"] == method) &
                          (long_df["cand_bin"] == label)].dropna(
                subset=["match_score", "snr_plot", "correct"])
            if len(sub) < 30 or sub["correct"].nunique() < 2:
                deltas.append(np.nan)
                continue
            X_sc = sub[["match_score"]].values
            X_bo = sub[["match_score", "snr_plot"]].values
            y = sub["correct"].values
            yt1, yp1 = _run_lr_cv(X_sc, y)
            yt2, yp2 = _run_lr_cv(X_bo, y)
            a1 = roc_auc_score(yt1, yp1)
            a2 = roc_auc_score(yt2, yp2)
            deltas.append(a2 - a1)

        arr = np.array(deltas)
        mask = ~np.isnan(arr)
        if mask.sum() >= 2:
            x = np.arange(len(CAND_LABELS))
            c = PALETTE.get(method, "#333333")
            ax.plot(x[mask], arr[mask], color=c, linewidth=1.5, marker="o",
                    markersize=4, label=method.capitalize())

    ax.axhline(y=0, color="grey", linewidth=0.5, linestyle="--")
    ax.set_xticks(range(len(CAND_LABELS)))
    ax.set_xticklabels(CAND_LABELS, fontsize=7)
    ax.set_xlabel("Number of Candidates")
    ax.set_ylabel("ΔAUC (Score+SNR − Score Only)")
    ax.legend(loc="upper left", fontsize=5, ncol=2, frameon=True,
              facecolor="white", edgecolor="#cccccc", framealpha=0.85)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def panel_c_roc_small_vs_large(ax, long_df):
    """ROC curves comparing small (<500) vs large (2k+) candidate pools (entropy)."""

    small_label = "100–500"
    large_label = "2k+"

    for label, lstyle, lw, alpha_ci in [
        (small_label, "--", 1.5, 0.10),
        (large_label, "-",  1.8, 0.15),
    ]:
        sub = long_df[(long_df["method"] == "entropy") &
                      (long_df["cand_bin"] == label)].dropna(
            subset=["match_score", "snr_plot", "correct"])
        if len(sub) < 30 or sub["correct"].nunique() < 2:
            continue

        # Score Only
        X_sc = sub[["match_score"]].values
        y = sub["correct"].values
        yt1, yp1 = _run_lr_cv(X_sc, y)
        auc1 = roc_auc_score(yt1, yp1)
        fpr1, tm1, tl1, th1 = _bootstrap_roc(yt1, yp1)
        ax.fill_between(fpr1, tl1, th1, color="#1f77b4", alpha=alpha_ci)
        ax.plot(fpr1, tm1, color="#1f77b4", linewidth=lw, linestyle=lstyle,
                label=f"{label} cand. — Score (AUC={auc1:.3f})")

        # Score + SNR
        X_bo = sub[["match_score", "snr_plot"]].values
        yt2, yp2 = _run_lr_cv(X_bo, y)
        auc2 = roc_auc_score(yt2, yp2)
        fpr2, tm2, tl2, th2 = _bootstrap_roc(yt2, yp2)
        ax.fill_between(fpr2, tl2, th2, color="#d62728", alpha=alpha_ci)
        ax.plot(fpr2, tm2, color="#d62728", linewidth=lw, linestyle=lstyle,
                label=f"{label} cand. — Score+SNR (AUC={auc2:.3f})")

    ax.plot([0, 1], [0, 1], "--", color="grey", linewidth=0.5)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.legend(loc="upper left", fontsize=5, frameon=True,
              facecolor="white", edgecolor="#cccccc", framealpha=0.85)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def panel_d_auc_bars(ax, long_df):
    """Grouped bar: AUC (Score Only vs Score+SNR) across candidate bins (entropy)."""

    sub = long_df[long_df["method"] == "entropy"].copy()
    auc_score = []
    auc_both = []
    counts = []

    for label in CAND_LABELS:
        sq = sub[(sub["cand_bin"] == label)].dropna(
            subset=["match_score", "snr_plot", "correct"])
        n = len(sq)
        counts.append(n)
        if n < 30 or sq["correct"].nunique() < 2:
            auc_score.append(0)
            auc_both.append(0)
            continue
        X_sc = sq[["match_score"]].values
        X_bo = sq[["match_score", "snr_plot"]].values
        y = sq["correct"].values
        yt1, yp1 = _run_lr_cv(X_sc, y)
        yt2, yp2 = _run_lr_cv(X_bo, y)
        auc_score.append(roc_auc_score(yt1, yp1))
        auc_both.append(roc_auc_score(yt2, yp2))

    x = np.arange(len(CAND_LABELS))
    w = 0.35
    bars1 = ax.bar(x - w/2, auc_score, w, color="#1f77b4", edgecolor="white",
                   linewidth=0.3, label="Score Only")
    bars2 = ax.bar(x + w/2, auc_both, w, color="#d62728", edgecolor="white",
                   linewidth=0.3, label="Score + SNR")

    for bar, val in zip(bars1, auc_score):
        if val > 0:
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                    f"{val:.3f}", ha="center", va="bottom",
                    fontsize=5.5, fontweight="bold", rotation=90)
    for bar, val in zip(bars2, auc_both):
        if val > 0:
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                    f"{val:.3f}", ha="center", va="bottom",
                    fontsize=5.5, fontweight="bold", rotation=90)

    # Count annotations
    for i, (n, label) in enumerate(zip(counts, CAND_LABELS)):
        ax.text(i, 0.02, f"n={n}", ha="center", va="bottom",
                fontsize=5, color="#555555")

    ax.set_xticks(x)
    ax.set_xticklabels(CAND_LABELS, fontsize=7)
    ax.set_ylabel("ROC AUC")
    ax.set_ylim(0, 1.05)
    ax.legend(loc="lower left", fontsize=6, frameon=True,
              facecolor="white", edgecolor="#cccccc", framealpha=0.85)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


# ═══════════════════════════════════════════════════════════════════════════
# 5. Main
# ═══════════════════════════════════════════════════════════════════════════

def main():
    print("=" * 60)
    print("MassSNR — Supplementary Figure 5")
    print("Impact of Library Size on SNR Effectiveness")
    print("=" * 60)

    print(f"\n[1] Loading {CSV_PATH} ...")
    long_df, methods = read_and_reshape(CSV_PATH)
    print(f"  {len(long_df):,} records, {len(methods)} methods")
    print(f"  Candidate bins:")
    for label in CAND_LABELS:
        n = (long_df["cand_bin"] == label).sum() // len(methods)
        print(f"    {label}: ~{n} queries")

    print("\n[2] Building figure ...")
    fig = plt.figure(figsize=(12.5, 9.5), facecolor="white")

    gs = GridSpec(2, 2, figure=fig,
                  left=0.05, right=0.98, bottom=0.06, top=0.95,
                  hspace=0.38, wspace=0.28)

    # Panel a
    ax_a = fig.add_subplot(gs[0, 0])
    panel_a_accuracy_by_candbin(ax_a, long_df)
    ax_a.set_title("Accuracy vs Library Size (Entropy)",
                   fontsize=9, fontweight="bold", loc="center", pad=2)
    add_panel_label(ax_a, "a")

    # Panel b
    ax_b = fig.add_subplot(gs[0, 1])
    panel_b_delta_auc(ax_b, long_df)
    ax_b.set_title("SNR Benefit (ΔAUC) vs Library Size",
                   fontsize=9, fontweight="bold", loc="center", pad=2)
    add_panel_label(ax_b, "b")

    # Panel c
    ax_c = fig.add_subplot(gs[1, 0])
    panel_c_roc_small_vs_large(ax_c, long_df)
    ax_c.set_title("ROC: Small vs Large Candidate Pool (Entropy)",
                   fontsize=9, fontweight="bold", loc="center", pad=2)
    add_panel_label(ax_c, "c")

    # Panel d
    ax_d = fig.add_subplot(gs[1, 1])
    panel_d_auc_bars(ax_d, long_df)
    ax_d.set_title("AUC: Score Only vs Score+SNR across Library Sizes",
                   fontsize=9, fontweight="bold", loc="center", pad=2)
    add_panel_label(ax_d, "d")

    print(f"\nSaving → {OUTPUT_PDF}")
    fig.savefig(OUTPUT_PDF, format="pdf")
    fig.savefig(OUTPUT_PNG, format="png")
    print(f"Saving → {OUTPUT_PNG}")
    print("\nDone — plot_supp_fig_5.pdf + plot_supp_fig_5.png")
    print("=" * 60)


if __name__ == "__main__":
    main()
