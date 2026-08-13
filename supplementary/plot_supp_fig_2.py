"""
plot_supp_fig_2.py
===================
Supplementary Figure 2: Impact of precursor mass tolerance window on
SNR-based confidence estimation and identification accuracy.

Reproduces Panel B (Accuracy Stratified by SNR) and Panel D (ROC Curve)
from the main figure_pipeline.py, for three precursor windows:
  ±5 Da, ±10 Da, ±20 Da.

Layout: 3 rows × 2 columns
  Row 1 — ±5 Da:   Panel b (left)  |  Panel c (right)
  Row 2 — ±10 Da:  Panel d (left)  |  Panel e (right)
  Row 3 — ±20 Da:  Panel f (left)  |  Panel g (right)

Data: scripts/output/MassSpecGym_Matching/benchmark_{5,10,20}Da.csv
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
from sklearn.metrics import (roc_auc_score, average_precision_score,
                              brier_score_loss, log_loss, roc_curve)

warnings.filterwarnings("ignore")

# ═══════════════════════════════════════════════════════════════════════════
# 0. Paths & configuration
# ═══════════════════════════════════════════════════════════════════════════

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.dirname(SCRIPT_DIR)
CSV_DIR = os.path.join(BASE_DIR, "analysis", "MassSpecGym_Matching")
OUTPUT_PDF = os.path.join(SCRIPT_DIR, "plot_supp_fig_2.pdf")
OUTPUT_PNG = os.path.join(SCRIPT_DIR, "plot_supp_fig_2.png")

# Fixed colour palette — same colours as the main Nature Methods figure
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

# ═══════════════════════════════════════════════════════════════════════════
# 1. Global matplotlib style — Nature Methods (compact for 3×2 grid)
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
    """Add a bold panel label at the top-left of an axes."""
    ax.text(x, y, label, transform=ax.transAxes,
            fontsize=11, fontweight="bold", ha="left", va="top")


# ═══════════════════════════════════════════════════════════════════════════
# 2. Read data & auto-detect methods
# ═══════════════════════════════════════════════════════════════════════════

def read_and_reshape(csv_path):
    """Read a benchmark CSV and return a long-format DataFrame + method list."""
    df = pd.read_csv(csv_path)

    dist_cols = [c for c in df.columns if c.endswith("_dist")]
    methods = sorted(set(c.replace("_dist", "") for c in dist_cols))
    methods = [m for m in methods if m in PALETTE]
    print(f"  Methods: {methods}")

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
            })

    long_df = pd.DataFrame(records)

    # Derived columns
    long_df["rank_plot"] = np.log10(long_df["rank"])
    long_df["rank_plot"] = long_df["rank_plot"].replace([np.inf, -np.inf], np.nan)

    # SNR plotting transform  log10(1 + SNR)
    long_df["snr_plot"] = np.where(
        long_df["snr"] > -1,
        np.log10(1 + long_df["snr"]),
        np.nan
    )

    # SNR threshold group (binary) and 3-way fixed-boundary tiers
    long_df["snr_group"] = np.where(long_df["snr"] >= SNR_THRESHOLD, "High", "Low")
    long_df["snr_tertile"] = pd.cut(
        long_df["snr"], bins=[0, 5, 100, 1000],
        labels=["Low SNR", "Mid SNR", "High SNR"],
        include_lowest=True
    )

    # Per-method quantiles
    long_df["score_quantile"] = long_df.groupby("method")["match_score"].transform(
        lambda x: pd.qcut(x, 10, labels=False, duplicates="drop") + 1
    )
    long_df["snr_quantile"] = long_df.groupby("method")["snr"].transform(
        lambda x: pd.qcut(x, 10, labels=False, duplicates="drop") + 1
    )

    n_dropped = long_df["snr_plot"].isna().sum()
    if n_dropped > 0:
        print(f"    {n_dropped} records with SNR ≤ −1 excluded from SNR plots")

    return long_df, methods


# ═══════════════════════════════════════════════════════════════════════════
# 3. Helpers
# ═══════════════════════════════════════════════════════════════════════════

def _significance_stars(p_val):
    if p_val < 0.0001: return "****"
    elif p_val < 0.001:  return "***"
    elif p_val < 0.01:   return "**"
    elif p_val < 0.05:   return "*"
    return ""


def _run_lr_cv(X, y, n_splits=5, seed=42):
    """5-fold stratified CV LogisticRegression → pooled y_true, y_prob."""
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
    """Bootstrap ROC → (base_fpr, mean_tpr, tpr_low, tpr_high)."""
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
    tpr_low  = np.percentile(tprs, 2.5, axis=0)
    tpr_high = np.percentile(tprs, 97.5, axis=0)

    return base_fpr, mean_tpr, tpr_low, tpr_high


# ═══════════════════════════════════════════════════════════════════════════
# 4. Left-column panel — Accuracy Stratified by SNR  (cf. Panel B)
# ═══════════════════════════════════════════════════════════════════════════

def draw_panel_b(ax, ax_tbl, long_df, title):
    """Accuracy across Score Quantiles × SNR tertiles with counts table."""

    sub = long_df.dropna(subset=["score_quantile", "correct", "snr_tertile", "rank_plot"])
    if sub.empty:
        ax.text(0.5, 0.5, "No data", transform=ax.transAxes, ha="center", va="center")
        return

    quants = sorted(sub["score_quantile"].unique())
    tiers = ["High SNR", "Mid SNR", "Low SNR"]

    # SNR ranges per tier (for legend)
    snr_ranges = {}
    for tier in tiers:
        t_vals = sub[sub["snr_tertile"] == tier]["snr"]
        snr_ranges[tier] = (t_vals.min(), t_vals.max())

    counts_table = {tier: [] for tier in tiers}
    sig_table    = []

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
            lbl = f"{tier} (SNR {lo:.1f}–{hi:.1f})"
            ax.plot(np.array(quants)[mask], accs_arr[mask],
                    color=SNR_TIER_COLORS[tier], linewidth=1.5, marker="o",
                    markersize=4, label=lbl)
            ax.fill_between(np.array(quants)[mask],
                            np.array(cl)[mask], np.array(ch)[mask],
                            color=SNR_TIER_COLORS[tier], alpha=0.12)
            for qi, a in zip(np.array(quants)[mask], accs_arr[mask]):
                ax.annotate(f"{a:.1f}", (qi, a), textcoords="offset points",
                            xytext=(0, 6), fontsize=5, ha="center",
                            color=SNR_TIER_COLORS[tier], fontweight="bold")

    # Significance row (bootstrap test High vs Low per quantile)
    for q in quants:
        sq_high = sub[(sub["score_quantile"] == q) & (sub["snr_tertile"] == "High SNR")]
        sq_low  = sub[(sub["score_quantile"] == q) & (sub["snr_tertile"] == "Low SNR")]
        if len(sq_high) > 1 and len(sq_low) > 1:
            h_vals = sq_high["correct"].values
            l_vals = sq_low["correct"].values
            obs_diff = h_vals.mean() - l_vals.mean()
            pooled = np.concatenate([h_vals, l_vals])
            boot_diffs = []
            for _ in range(1000):
                np.random.shuffle(pooled)
                bh = pooled[:len(h_vals)].mean()
                bl = pooled[len(h_vals):].mean()
                boot_diffs.append(bh - bl)
            p_val = (np.abs(boot_diffs) >= np.abs(obs_diff)).mean()
            sig_table.append(_significance_stars(p_val))
        else:
            sig_table.append("")

    # ── Counts + significance table ──
    tbl_data = []
    row_labels_table = []
    for tier in tiers:
        row_labels_table.append(tier.split()[0])       # "High", "Mid", "Low"
        tbl_data.append([str(c) for c in counts_table[tier]])
    row_labels_table.append("Sig")
    tbl_data.append(sig_table)

    table = ax_tbl.table(cellText=tbl_data, rowLabels=row_labels_table,
                         loc="center", cellLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(4.5)
    table.scale(1.0, 1.2)
    n_cols = len(tbl_data[0])
    for i, tier in enumerate(tiers):
        for j in range(n_cols):
            if (i, j) in table.get_celld():
                table[i, j].set_facecolor(SNR_TIER_COLORS[tier])
                table[i, j].set_alpha(0.10)

    ax.set_xlabel("Score Quantile")
    ax.set_ylabel("Accuracy (%)")
    ax.set_xticks(quants)
    ax.set_xticklabels([f"Q{q}" for q in quants], fontsize=6.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="lower right", fontsize=5.5, frameon=True,
              facecolor="white", edgecolor="#cccccc", framealpha=0.85)


# ═══════════════════════════════════════════════════════════════════════════
# 5. Right-column panel — ROC Curve  (cf. Panel D)
# ═══════════════════════════════════════════════════════════════════════════

def draw_panel_d(ax, long_df):
    """ROC curve (entropy method) with a performance-metrics table inset."""

    sub = long_df[long_df["method"] == "entropy"].dropna(
        subset=["match_score", "snr_plot", "correct"]).copy()

    if len(sub) < 100:
        ax.text(0.5, 0.5, "Insufficient data", transform=ax.transAxes,
                ha="center", va="center")
        return

    X_score = sub[["match_score"]].values
    X_both  = sub[["match_score", "snr_plot"]].values
    y = sub["correct"].values

    # 5-fold CV predictions
    y_true_1, y_prob_1 = _run_lr_cv(X_score, y)
    y_true_2, y_prob_2 = _run_lr_cv(X_both, y)

    # Metrics
    auc1   = roc_auc_score(y_true_1, y_prob_1)
    auc2   = roc_auc_score(y_true_2, y_prob_2)
    pr1    = average_precision_score(y_true_1, y_prob_1)
    pr2    = average_precision_score(y_true_2, y_prob_2)
    brier1 = brier_score_loss(y_true_1, y_prob_1)
    brier2 = brier_score_loss(y_true_2, y_prob_2)
    ll1    = log_loss(y_true_1, y_prob_1)
    ll2    = log_loss(y_true_2, y_prob_2)

    # ── ROC curves with bootstrap CI ──
    fpr1, tpr1_mean, tpr1_lo, tpr1_hi = _bootstrap_roc(y_true_1, y_prob_1)
    fpr2, tpr2_mean, tpr2_lo, tpr2_hi = _bootstrap_roc(y_true_2, y_prob_2)

    ax.plot([0, 1], [0, 1], "--", color="grey", linewidth=0.6, label="Chance")
    ax.fill_between(fpr1, tpr1_lo, tpr1_hi, color="#1f77b4", alpha=0.12)
    ax.plot(fpr1, tpr1_mean, color="#1f77b4", linewidth=1.5,
            label=f"Score Only (AUC={auc1:.3f})")
    ax.fill_between(fpr2, tpr2_lo, tpr2_hi, color="#d62728", alpha=0.12)
    ax.plot(fpr2, tpr2_mean, color="#d62728", linewidth=1.5,
            label=f"Score + SNR (AUC={auc2:.3f})")

    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.legend(loc="lower right", fontsize=6, frameon=True,
              facecolor="white", edgecolor="#cccccc", framealpha=0.85)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # ── Performance table (inset bottom-right) ──
    def _fmt(v1, v2, lower_better=False):
        if lower_better:
            pct = (v2 - v1) / abs(v1) * 100 if abs(v1) > 1e-10 else 0
            sign = "+" if pct > 0 else ""
            col = "green" if pct < 0 else "red"
            return f"{sign}{pct:.1f}%", col
        else:
            diff = v2 - v1
            sign = "+" if diff > 0 else ""
            col = "green" if diff > 0 else "red"
            return f"{sign}{diff:.3f}", col

    metrics = [
        ("ROC AUC",     auc1,   auc2,   False),
        ("PR AUC",      pr1,    pr2,    False),
        ("Brier Score", brier1, brier2, True),
        ("Log Loss",    ll1,    ll2,    True),
    ]

    tbl_data = []
    for name, v1, v2, lb in metrics:
        imp, col = _fmt(v1, v2, lb)
        tbl_data.append([name, f"{v1:.4f}", f"{v2:.4f}", imp])

    ax_ins = inset_axes(ax, width="48%", height="42%", loc="lower right",
                        borderpad=1.5)
    ax_ins.axis("off")

    col_labels = ["Metric", "Score", "Score+SNR", "Δ"]
    table = ax_ins.table(cellText=tbl_data, colLabels=col_labels, loc="center",
                         cellLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(6.5)
    table.scale(1.0, 1.6)
    for j in range(len(col_labels)):
        table[0, j].set_facecolor("#e0e0e0")
        table[0, j].set_fontsize(6.5)
        table[0, j].set_text_props(fontweight="bold", fontfamily="Arial")
    for i, (name, v1, v2, lb) in enumerate(metrics):
        imp, col = _fmt(v1, v2, lb)
        cell = table[i + 1, 3]
        cell.get_text().set_color(col)
        cell.get_text().set_fontweight("bold")


# ═══════════════════════════════════════════════════════════════════════════
# 6. Main — build the 3×2 figure
# ═══════════════════════════════════════════════════════════════════════════

def main():
    print("=" * 60)
    print("MassSNR — Supplementary Figure 2")
    print("Precursor Window Comparison")
    print("=" * 60)

    # ── Load all three CSVs ──
    datasets = {}
    window_info = [
        (1,  "benchmark_1Da.csv"),
        (5,  "benchmark_5Da.csv"),
        (10, "benchmark_10Da.csv"),
    ]
    for tol_da, fname in window_info:
        csv_path = os.path.join(CSV_DIR, fname)
        print(f"\n[{tol_da} Da] {csv_path}")
        if not os.path.exists(csv_path):
            print(f"  ⚠ File not found — skipping")
            continue
        long_df, methods = read_and_reshape(csv_path)
        n = len(long_df)
        acc = long_df["correct"].mean()
        high_n = (long_df["snr_group"] == "High").sum()
        low_n  = (long_df["snr_group"] == "Low").sum()
        print(f"  {n:,} records | Top-1 acc = {acc:.4f} | "
              f"High SNR (≥{SNR_THRESHOLD}): {high_n:,} | "
              f"Low SNR (<{SNR_THRESHOLD}): {low_n:,}")
        datasets[tol_da] = long_df

    if not datasets:
        print("\nERROR: No benchmark CSV files found. "
              "Run benchmark_spectral_distance.py first.")
        sys.exit(1)

    # ── Build figure ──
    print("\nBuilding figure …")
    fig = plt.figure(figsize=(12.0, 14.0), facecolor="white")

    # Main grid: 3 rows × 2 columns
    gs = GridSpec(3, 2, figure=fig,
                  left=0.06, right=0.98, bottom=0.03, top=0.98,
                  hspace=0.42, wspace=0.28)

    tol_labels = {1: "±1 Da", 5: "±5 Da", 10: "±10 Da"}
    panel_letters = [("a", "b"), ("c", "d"), ("e", "f")]

    for row_idx, tol_da in enumerate([1, 5, 10]):
        if tol_da not in datasets:
            continue
        long_df = datasets[tol_da]
        letters = panel_letters[row_idx]

        # ── Left column: Accuracy stratified by SNR ──
        # Extra spacing between axes and table via larger hspace
        gsB = gs[row_idx, 0].subgridspec(2, 1, height_ratios=[3.2, 0.8],
                                          hspace=0.30)
        axB = fig.add_subplot(gsB[0])
        axB_tbl = fig.add_subplot(gsB[1])
        axB_tbl.axis("off")

        draw_panel_b(axB, axB_tbl, long_df,
                     title=f"{tol_labels[tol_da]}  —  Accuracy Stratified by SNR")
        add_panel_label(axB, letters[0])

        # ── Right column: ROC curve ──
        axD = fig.add_subplot(gs[row_idx, 1])
        draw_panel_d(axD, long_df)
        axD.set_title(f"{tol_labels[tol_da]}  —  ROC: Score Only vs Score+SNR",
                      fontsize=8.5, fontweight="bold", loc="center", pad=4)
        add_panel_label(axD, letters[1])

    # ── Save ──
    print(f"\nSaving → {OUTPUT_PDF}")
    fig.savefig(OUTPUT_PDF, format="pdf")
    fig.savefig(OUTPUT_PNG, format="png")
    print(f"Saving → {OUTPUT_PNG}")
    print("\nDone — plot_supp_fig_2.pdf + plot_supp_fig_2.png")
    print("=" * 60)


if __name__ == "__main__":
    main()
