"""
plot_supp_fig_6.py
===================
Supplementary Figure 6: Per-method ROC comparison of confidence
metrics on CASMI 2022 data (DeepMass / MetFrag / SIRIUS, v1).

Metrics:
  — Top-2 Margin  (difference between #1 and #2 Structure Scores)
  — SNR (uniform background, no Tanimoto weighting)
  — SNR (full, with Tanimoto background weighting)

Layout: 2 rows × 2 columns
  a — DeepMass   b — MetFrag
  c — SIRIUS     d — PR AUC summary bar chart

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
CASMI_DIR = os.path.join(BASE_DIR, "data", "CASMI")
MGF_PATH = os.path.join(CASMI_DIR, "all_casmi.mgf")
CONVERTED_DIR = os.path.join(CASMI_DIR, "converted")
OUTPUT_PDF = os.path.join(SCRIPT_DIR, "plot_supp_fig_6.pdf")
OUTPUT_PNG = os.path.join(SCRIPT_DIR, "plot_supp_fig_6.png")

METHODS = ["deepmass_1", "metfrag_r", "sirius_1"]
METHOD_LABELS = {
    "deepmass_1": "DeepMass 2.0",
    "metfrag_r":  "MetFrag 2.5",
    "sirius_1":   "SIRIUS 5.8",
}
METRIC_COLORS = {
    "Top-2 Margin":      "#ff7f0e",
    "SNR (uniform bg)":  "#2ca02c",
    "SNR (full)":        "#d62728",
}

SNR_GAMMA = 2.0
SNR_ALPHA = 10.0
SNR_MAX = 1000.0

sys.path.insert(0, BASE_DIR)
from mass_snr._core import weighted_sem_snr as _compute_snr
from mass_snr._fingerprint import smiles_to_fp

# ═══════════════════════════════════════════════════════════════════════════
# 1. Global matplotlib style
# ═══════════════════════════════════════════════════════════════════════════

plt.rcParams.update({
    "font.family":        "sans-serif",
    "font.sans-serif":    ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size":          7,
    "axes.titlesize":     8,
    "axes.labelsize":     7,
    "xtick.labelsize":    6,
    "ytick.labelsize":    6,
    "legend.fontsize":    5.5,
    "figure.dpi":         300,
    "savefig.dpi":        300,
    "savefig.bbox":       "tight",
    "savefig.pad_inches": 0.05,
    "axes.linewidth":     0.7,
    "xtick.major.width":  0.5,
    "ytick.major.width":  0.5,
    "xtick.major.size":   2.5,
    "ytick.major.size":   2.5,
    "legend.frameon":     False,
})


def add_panel_label(ax, label, x=-0.10, y=1.03):
    ax.text(x, y, label, transform=ax.transAxes,
            fontsize=11, fontweight="bold", ha="left", va="top")


# ═══════════════════════════════════════════════════════════════════════════
# 2. Data loading & metric computation
# ═══════════════════════════════════════════════════════════════════════════

def parse_mgf(filepath):
    challenges = {}
    current_name = None
    current_data = {}
    with open(filepath, "r", encoding="utf-8") as f:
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
                current_data = {}
    return challenges


def parse_candidates(filepath):
    candidates = []
    with open(filepath, "r", encoding="utf-8") as f:
        reader = csv.reader(f)
        next(reader, None)
        for row in reader:
            if len(row) < 8:
                continue
            smiles = row[3].strip() if len(row) > 3 else ""
            inchikey = row[4].strip() if len(row) > 4 else ""
            ss_str = row[7].strip() if len(row) > 7 else ""
            try:
                score = float(ss_str) if ss_str else float("nan")
            except ValueError:
                score = float("nan")
            candidates.append({"smiles": smiles, "inchikey": inchikey,
                               "score": score})
    return candidates


def find_correct_idx(candidates, true_inchikey):
    true_prefix = true_inchikey[:14].upper()
    for i, c in enumerate(candidates):
        if c["inchikey"][:14].upper() == true_prefix:
            return i
    return None


def compute_metrics_for_method(method, challenges, fp_cache):
    """Compute all 4 confidence metrics for one method."""
    method_dir = os.path.join(CONVERTED_DIR, method)
    rows = []
    n_missing = 0
    n_no_hit = 0

    for ch_name in sorted(challenges.keys(),
                          key=lambda x: int(x.split("_")[-1])):
        ch_data = challenges[ch_name]
        true_ik = ch_data.get("inchikey", "")
        if not true_ik:
            n_missing += 1
            continue

        csv_path = os.path.join(method_dir, f"{ch_name}.csv")
        if not os.path.exists(csv_path):
            n_missing += 1
            continue

        candidates = parse_candidates(csv_path)
        if len(candidates) < 2:
            n_missing += 1
            continue

        correct_idx = find_correct_idx(candidates, true_ik)
        if correct_idx is None:
            n_no_hit += 1
            continue

        n = len(candidates)
        scores = np.array([c["score"] for c in candidates], dtype=np.float64)
        nan_mask = np.isnan(scores)
        if np.any(nan_mask):
            scores[nan_mask] = -np.inf

        sorted_order = np.argsort(-scores)
        rankings = np.zeros(n, dtype=int)
        for rp, oi in enumerate(sorted_order):
            rankings[oi] = rp + 1

        rank = int(rankings[correct_idx])
        correct = int(rank == 1)
        score = float(scores[correct_idx])

        # Top-2 margin
        top1_score = scores[sorted_order[0]]
        top2_score = scores[sorted_order[1]] if n >= 2 else top1_score
        top2_margin = float(top1_score - top2_score)

        # Background
        bg_mask = np.ones(n, dtype=bool)
        bg_mask[correct_idx] = False
        bg_scores = scores[bg_mask]

        correct_smiles = candidates[correct_idx]["smiles"]
        ref_fp = fp_cache.get(correct_smiles)

        # Tanimoto distances for full SNR
        if ref_fp is not None and np.sum(bg_mask) > 0:
            bg_dists = np.zeros(np.sum(bg_mask), dtype=np.float64)
            for k, j in enumerate(np.where(bg_mask)[0]):
                fp_j = fp_cache.get(candidates[j]["smiles"])
                if fp_j is not None:
                    inter = float(np.dot(ref_fp, fp_j))
                    union = float(np.sum(ref_fp) + np.sum(fp_j) - inter)
                    bg_dists[k] = 1.0 - (inter / union) if union > 0 else 1.0
                else:
                    s_norm = max(0.0, min(1.0, float(scores[j])))
                    bg_dists[k] = 1.0 - s_norm
        else:
            bg_dists = np.clip(1.0 - np.maximum(bg_scores, 0.0), 0.0, 1.0)

        snr_val = np.nan
        snr_uniform_val = np.nan

        if np.sum(bg_mask) > 0:
            finite_mask = np.isfinite(bg_scores)
            if np.sum(finite_mask) > 0:
                try:
                    result = _compute_snr(
                        s_target=float(scores[correct_idx]),
                        background_scores=bg_scores[finite_mask],
                        background_distances=bg_dists[finite_mask],
                        gamma=SNR_GAMMA, alpha=SNR_ALPHA, snr_max=SNR_MAX,
                    )
                    snr_val = float(result["snr"])
                except Exception:
                    snr_val = np.nan

                uniform_dists = np.ones(np.sum(finite_mask), dtype=np.float64)
                try:
                    result_u = _compute_snr(
                        s_target=float(scores[correct_idx]),
                        background_scores=bg_scores[finite_mask],
                        background_distances=uniform_dists,
                        gamma=SNR_GAMMA, alpha=SNR_ALPHA, snr_max=SNR_MAX,
                    )
                    snr_uniform_val = float(result_u["snr"])
                except Exception:
                    snr_uniform_val = np.nan

        rows.append({
            "challenge":   ch_name,
            "correct":     correct,
            "rank":        rank,
            "score":       score,
            "top2_margin": top2_margin,
            "snr_uniform": snr_uniform_val,
            "snr":         snr_val,
        })

    df = pd.DataFrame(rows)
    print(f"  {method}: {len(df)} evaluated ({n_missing} missing, {n_no_hit} no-hit)")
    return df


def build_fp_cache(challenges):
    """Collect all SMILES from MGF + all method CSVs, compute fingerprints."""
    all_smiles = set()
    for ch_data in challenges.values():
        smi = ch_data.get("smiles", "")
        if smi:
            all_smiles.add(smi)
    for method in METHODS:
        method_dir = os.path.join(CONVERTED_DIR, method)
        if not os.path.isdir(method_dir):
            continue
        for ch_name in challenges:
            csv_path = os.path.join(method_dir, f"{ch_name}.csv")
            if not os.path.exists(csv_path):
                continue
            for c in parse_candidates(csv_path):
                if c["smiles"]:
                    all_smiles.add(c["smiles"])

    print(f"  Computing fingerprints for {len(all_smiles):,} unique SMILES ...")
    fp_cache = {}
    n_ok, n_fail = 0, 0
    for smi in sorted(all_smiles):
        try:
            fp_cache[smi] = smiles_to_fp(smi, fp_type="morgan", radius=2,
                                          n_bits=2048)
            n_ok += 1
        except Exception:
            n_fail += 1
    print(f"  Fingerprints: {n_ok:,} OK, {n_fail:,} failed")
    return fp_cache


# ═══════════════════════════════════════════════════════════════════════════
# 3. LR CV helpers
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
# 4. Draw one method ROC panel (4 curves + table)
# ═══════════════════════════════════════════════════════════════════════════

def draw_method_roc(ax, df, title):
    """Draw 4 ROC curves for the 4 metrics on *ax*.
    Legend labels are clean (no AUC annotation)."""

    metrics_config = [
        ("top2_margin", "Top-2 Margin"),
        ("snr_uniform", "SNR (uniform bg)"),
        ("snr",         "SNR (full)"),
    ]

    sub = df.dropna(subset=["correct"]).copy()
    if len(sub) < 30 or sub["correct"].nunique() < 2:
        ax.text(0.5, 0.5, "Insufficient data", transform=ax.transAxes,
                ha="center", va="center")
        return

    for col, label in metrics_config:
        sub_m = sub.dropna(subset=[col])
        if len(sub_m) < 30 or sub_m["correct"].nunique() < 2:
            continue

        X = sub_m[[col]].values
        y = sub_m["correct"].values
        yt, yp = _run_lr_cv(X, y)

        fpr, tm, tl, th = _bootstrap_roc(yt, yp)
        c = METRIC_COLORS[label]
        ax.fill_between(fpr, tl, th, color=c, alpha=0.10)
        ax.plot(fpr, tm, color=c, linewidth=1.3, label=label)

    ax.plot([0, 1], [0, 1], "--", color="grey", linewidth=0.5)

    ax.set_title(title, fontsize=9, fontweight="bold", loc="center", pad=2)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.legend(loc="upper left", fontsize=5.5, frameon=True,
              facecolor="white", edgecolor="#cccccc", framealpha=0.85)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


# ═══════════════════════════════════════════════════════════════════════════
# 5. Summary bar chart
# ═══════════════════════════════════════════════════════════════════════════

def draw_summary_bars(ax, all_data):
    """Grouped bar chart: PR AUC per metric × method."""

    metric_cols = ["top2_margin", "snr_uniform", "snr"]
    metric_labels_full = ["Top-2 Margin", "SNR (uniform bg)", "SNR (full)"]
    metric_labels_short = ["Margin", "SNR (u)", "SNR"]

    pr_matrix = {}  # method → [pr_score, pr_margin, pr_snr0, pr_snr]
    for method in METHODS:
        if method not in all_data:
            continue
        df = all_data[method]
        prs = []
        for col in metric_cols:
            sub = df.dropna(subset=[col, "correct"])
            if len(sub) < 30 or sub["correct"].nunique() < 2:
                prs.append(0)
                continue
            X = sub[[col]].values
            y = sub["correct"].values
            yt, yp = _run_lr_cv(X, y)
            prs.append(average_precision_score(yt, yp))
        pr_matrix[method] = prs

    methods_w_data = [m for m in METHODS if m in pr_matrix]
    if not methods_w_data:
        return

    n_methods = len(methods_w_data)
    n_metrics = len(metric_cols)
    x = np.arange(n_methods)
    w = 0.2

    for mi, (col, label) in enumerate(zip(metric_cols, metric_labels_short)):
        vals = [pr_matrix[m][mi] for m in methods_w_data]
        offset = (mi - (n_metrics - 1) / 2) * w
        bars = ax.bar(x + offset, vals, w, color=METRIC_COLORS[
            metric_labels_full[mi]], edgecolor="white", linewidth=0.3, label=label)
        for bar, val in zip(bars, vals):
            if val > 0.01:
                ax.text(bar.get_x() + bar.get_width() / 2,
                        bar.get_height() + 0.01,
                        f"{val:.3f}", ha="center", va="bottom",
                        fontsize=4.8, fontweight="bold", rotation=90)

    ax.set_xticks(x)
    ax.set_xticklabels([METHOD_LABELS.get(m, m) for m in methods_w_data],
                       fontsize=6.5, rotation=15, ha="right")
    ax.set_ylabel("PR AUC")
    ax.set_ylim(0, 1.05)
    ax.legend(loc="upper right", fontsize=5.5, ncol=2, frameon=True,
              facecolor="white", edgecolor="#cccccc", framealpha=0.85)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


# ═══════════════════════════════════════════════════════════════════════════
# 6. Main
# ═══════════════════════════════════════════════════════════════════════════

def main():
    print("=" * 60)
    print("MassSNR — Supplementary Figure 6")
    print("Confidence Metric Comparison across CASMI Methods")
    print("=" * 60)

    # ── Load MGF ──
    print("\n[1] Loading MGF ...")
    challenges = parse_mgf(MGF_PATH)
    print(f"  {len(challenges)} challenges")

    # ── Build fingerprint cache ──
    print("\n[2] Building fingerprint cache ...")
    fp_cache = build_fp_cache(challenges)

    # ── Compute metrics for all methods ──
    print("\n[3] Computing confidence metrics for all methods ...")
    all_data = {}
    for method in METHODS:
        df = compute_metrics_for_method(method, challenges, fp_cache)
        all_data[method] = df

    # ── Build figure: 3 rows × 2 columns ──
    print("\n[4] Building figure ...")
    fig = plt.figure(figsize=(14, 13), facecolor="white")

    gs = GridSpec(2, 2, figure=fig,
                  left=0.04, right=0.98, bottom=0.04, top=0.97,
                  hspace=0.42, wspace=0.30)

    panel_letters = ["a", "b", "c", "d"]
    panel_methods = ["deepmass_1", "metfrag_r", "sirius_1"]

    for idx, method in enumerate(panel_methods):
        row, col = divmod(idx, 2)
        ax = fig.add_subplot(gs[row, col])
        df = all_data.get(method)
        if df is not None and len(df) > 0:
            n_correct = df["correct"].sum()
            label = METHOD_LABELS.get(method, method)
            title = f"{label}  (n={len(df)}, acc={n_correct/len(df):.3f})"
            draw_method_roc(ax, df, title)
        add_panel_label(ax, panel_letters[idx])

    # Panel d: Summary bar chart
    ax_f = fig.add_subplot(gs[1, 1])
    draw_summary_bars(ax_f, all_data)
    ax_f.set_title("PR AUC Comparison across Methods & Metrics",
                   fontsize=9, fontweight="bold", loc="center", pad=2)
    add_panel_label(ax_f, "d")

    # ── Save ──
    print(f"\nSaving → {OUTPUT_PDF}")
    fig.savefig(OUTPUT_PDF, format="pdf")
    fig.savefig(OUTPUT_PNG, format="png")
    print(f"Saving → {OUTPUT_PNG}")
    print("\nDone — plot_supp_fig_6.pdf + plot_supp_fig_6.png")
    print("=" * 60)


if __name__ == "__main__":
    main()
