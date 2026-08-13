"""
plot_supp_fig_4.py
===================
Supplementary Figure 4: Per-method ROC — Score Only vs Score+SNR
(±10 Da precursor window, 6 non-entropy methods).

Each panel shows the ROC curve for a single method comparing a
logistic regression model using Score Only versus Score + SNR.

Layout: 2 rows × 3 columns
  a — cosine     b — euclidean    c — manhattan
  d — chebyshev  e — fidelity     f — jaccard

Data: scripts/output/MassSpecGym_Matching/benchmark_10Da.csv
"""

import os, sys, warnings
import numpy as np
import pandas as pd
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
CSV_PATH = os.path.join(BASE_DIR, "analysis", "MassSpecGym_Matching",
                        "benchmark_10Da.csv")
OUTPUT_PDF = os.path.join(SCRIPT_DIR, "plot_supp_fig_4.pdf")
OUTPUT_PNG = os.path.join(SCRIPT_DIR, "plot_supp_fig_4.png")

METHODS = ["cosine", "euclidean", "manhattan", "chebyshev", "fidelity", "jaccard"]
METHOD_LABELS = {
    "cosine":    "Cosine",
    "euclidean": "Euclidean",
    "manhattan": "Manhattan",
    "chebyshev": "Chebyshev",
    "fidelity":  "Fidelity",
    "jaccard":   "Jaccard",
}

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
            snr_val = row[f"{m}_snr"]
            records.append({
                "method":       m,
                "match_score":  row[f"{m}_dist"],
                "snr":          snr_val,
                "correct":      int(row[f"{m}_rank"] == 1),
            })

    long_df = pd.DataFrame(records)

    # SNR plotting transform  log10(1 + SNR)
    long_df["snr_plot"] = np.where(
        long_df["snr"] > -1,
        np.log10(1 + long_df["snr"]),
        np.nan
    )

    return long_df


# ═══════════════════════════════════════════════════════════════════════════
# 3. LR CV helpers
# ═══════════════════════════════════════════════════════════════════════════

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
# 4. Draw ROC panel for a single method
# ═══════════════════════════════════════════════════════════════════════════

def draw_roc_panel(ax, long_df, method):
    """ROC curve + performance table inset for *method*."""

    sub = long_df[long_df["method"] == method].dropna(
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

    ax.set_title(METHOD_LABELS.get(method, method.capitalize()),
                 fontsize=9, fontweight="bold", loc="center", pad=2)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.legend(loc="lower right", fontsize=5.5, frameon=True,
              facecolor="white", edgecolor="#cccccc", framealpha=0.85)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # ── Performance table inset ──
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
    table.set_fontsize(6)
    table.scale(1.0, 1.6)
    for j in range(len(col_labels)):
        table[0, j].set_facecolor("#e0e0e0")
        table[0, j].set_fontsize(6)
        table[0, j].set_text_props(fontweight="bold", fontfamily="Arial")
    for i, (name, v1, v2, lb) in enumerate(metrics):
        imp, col = _fmt(v1, v2, lb)
        cell = table[i + 1, 3]
        cell.get_text().set_color(col)
        cell.get_text().set_fontweight("bold")


# ═══════════════════════════════════════════════════════════════════════════
# 5. Main
# ═══════════════════════════════════════════════════════════════════════════

def main():
    print("=" * 60)
    print("MassSNR — Supplementary Figure 4")
    print("Per-method ROC: Score Only vs Score+SNR  (±10 Da)")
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
        draw_roc_panel(ax, long_df, method)
        add_panel_label(ax, panel_labels[idx])

    # ── Save ──
    print(f"\nSaving → {OUTPUT_PDF}")
    fig.savefig(OUTPUT_PDF, format="pdf")
    fig.savefig(OUTPUT_PNG, format="png")
    print(f"Saving → {OUTPUT_PNG}")
    print("\nDone — plot_supp_fig_4.pdf + plot_supp_fig_4.png")
    print("=" * 60)


if __name__ == "__main__":
    main()
