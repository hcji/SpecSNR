#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""plot_revision_table_1.py
=========================
Revision Table 1: four S3NR metrics for six gamma values.

The script scores the MassSpecGym +-5 Da benchmark, evaluates
gamma = 0.1, 0.25, 0.5, 1, 2, 3 and writes a table image with:
  - cumulative top-1 accuracy curve AUC   (Fig. 2D algorithm)
  - SNR-only ROC AUC                       (Fig. 2E)
  - Score+SNR gain over Score only (dAUC)  (Fig. 2E)
  - structural-similarity rho               (Fig. 2H)

Per-query entropy scores and Morgan distances are computed once and kept
in memory; only the table image is written.

Code dependencies:
  ./plot_revision_figure_1.py   shared library / query-map / peak helpers
  ./plot_revision_figure_2.py   FingerprintCache (Morgan distances)
  ../distance/                  spectrum cleaning, peak matching, entropy
  ../mass_snr/                  S3NR core (weighted_sem_snr)

Input data (read-only):
  ./_fingerprint_cache/   Morgan/RDF/E3FP matrices (input asset)
  ../analysis/MassSpecGym_Matching/benchmark_5Da.csv
  ../analysis/MassSpecGym_Matching/_cache/
  ../data/MassSpecGym/MassSpecGym1.5_query.tsv

Outputs in this folder (figures only, no intermediate files):
  plot_revision_table_1.png / .pdf / .svg

Run with the base Python environment (matplotlib works there).
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
import os
import sys
import time

import numpy as np
import pandas as pd

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.dirname(SCRIPT_DIR)
sys.path.insert(0, SCRIPT_DIR)
sys.path.insert(0, BASE_DIR)

# Shared revision functions / paths under D:/SpecSNR.
import plot_revision_figure_1 as rev1          # noqa: E402
import plot_revision_figure_2 as rev2          # noqa: E402
from mass_snr._core import weighted_sem_snr     # noqa: E402

from sklearn.linear_model import LogisticRegression      # noqa: E402
from sklearn.metrics import roc_auc_score                 # noqa: E402
from sklearn.model_selection import StratifiedKFold       # noqa: E402
from sklearn.preprocessing import StandardScaler          # noqa: E402
from scipy.stats import spearmanr                         # noqa: E402

try:
    from tqdm import tqdm
    HAS_TQDM = True
except ImportError:                                       # pragma: no cover
    HAS_TQDM = False
    def tqdm(iterable, **kwargs):
        return iterable


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
GAMMAS = [0.1, 0.25, 0.5, 1.0, 2.0, 3.0]
REF_GAMMA = 2.0
OUT_PNG = os.path.join(SCRIPT_DIR, "plot_revision_table_1.png")
OUT_PDF = os.path.join(SCRIPT_DIR, "plot_revision_table_1.pdf")
OUT_SVG = os.path.join(SCRIPT_DIR, "plot_revision_table_1.svg")
MIN_FRAC = 0.05


# ---------------------------------------------------------------------------
# Per-query entropy / Morgan-distance scoring (in memory only)
# ---------------------------------------------------------------------------
_LIB = None
_FP = None
_QMAP = None
_PEAK_CACHE = {}


def _init_worker():
    global _LIB, _FP, _QMAP, _PEAK_CACHE
    _LIB = rev1.Library(rev1.CACHE_DIR)
    _FP = rev2.FingerprintCache(rev2.FP_CACHE_DIR, _LIB.smiles)
    _QMAP = rev1.load_query_map()
    _PEAK_CACHE = {}


def _clean_lib_peaks(i: int):
    p = _PEAK_CACHE.get(i)
    if p is None:
        p = rev1.clean_spectrum(_LIB.peaks(i))
        _PEAK_CACHE[i] = p
    return p


def _eval_query(identifier: str, q: dict):
    cand = _LIB.candidates(q["adduct"], q["pmz"], rev1.TOL)
    n = len(cand)
    if n < 2:
        return None, "few_candidates"

    qraw = rev1.peaks_from_strings(q["mzs"], q["intensities"])
    qclean = rev1.clean_spectrum(qraw)
    if len(qclean) == 0:
        return None, "empty_query"

    scores = np.zeros(n, dtype=np.float64)
    for j, lib_idx in enumerate(cand):
        peaks = _clean_lib_peaks(lib_idx)
        if len(peaks) == 0:
            continue
        try:
            scores[j] = float(rev1.entropy_similarity(
                qclean, peaks, method="entropy", ms2_da=0.02,
                need_clean_spectra=False, need_normalize_result=True))
        except Exception:
            pass

    order = np.argsort(-scores)
    top_pos = int(order[0])
    top1_score = float(scores[top_pos])

    bg_mask = np.ones(n, dtype=bool)
    bg_mask[top_pos] = False
    bg_scores = scores[bg_mask]
    rows = _FP.rows_for(cand)
    dist, _ref_missing, _fallback_frac = _FP.background_distances(
        rows, top_pos, bg_scores, "morgan")

    return {
        "compound_identifier": identifier,
        "scores": scores.astype(np.float32),
        "dist": np.asarray(dist, dtype=np.float32),
        "top1_pos": np.int32(top_pos),
        "top1_score": np.float32(top1_score),
    }, "ok"


def _worker(task):
    from collections import defaultdict

    identifiers = task
    results = []
    statuses = defaultdict(int)
    for identifier in identifiers:
        q = _QMAP.get(identifier)
        if q is None:
            statuses["missing_query"] += 1
            continue
        try:
            rec, status = _eval_query(identifier, q)
        except Exception:
            statuses["exception"] += 1
            continue
        statuses[status] += 1
        if rec is not None:
            results.append(rec)
    return results, dict(statuses)


def collect_query_stats(workers: int, limit: int | None,
                        chunk_size: int = 5) -> dict[str, dict]:
    truth = pd.read_csv(rev1.TRUTH_CSV, usecols=["compound_identifier"])
    ids = list(dict.fromkeys(truth["compound_identifier"].astype(str)))
    if limit:
        ids = ids[:limit]
    print(f"Scoring {len(ids):,} queries with {workers} workers "
          "(entropy + Morgan distances, in memory)")

    t0 = time.time()
    results = {}
    statuses = {}
    ctx = mp.get_context("spawn")
    with ctx.Pool(processes=workers, initializer=_init_worker) as pool:
        chunks = [ids[i:i + chunk_size]
                  for i in range(0, len(ids), chunk_size)]
        it = pool.imap_unordered(_worker, chunks)
        for recs, st in tqdm(it, total=len(chunks), desc="  queries",
                             unit="chunk", disable=not HAS_TQDM):
            for rec in recs:
                results[rec["compound_identifier"]] = rec
            for k, v in st.items():
                statuses[k] = statuses.get(k, 0) + v
    print(f"Scored {len(results):,} queries in {time.time() - t0:.0f}s; "
          f"statuses={statuses}")
    return results


# ---------------------------------------------------------------------------
# Metric helpers
# ---------------------------------------------------------------------------
def cumulative_curve(y, vals, min_frac=MIN_FRAC, n_points=200):
    """Cumulative top-1 accuracy curve, same as the original Fig. 2D."""
    y = np.asarray(y, dtype=float)
    vals = np.asarray(vals, dtype=float)
    order = np.argsort(-vals)
    y_sorted = y[order]
    n = len(y_sorted)
    fracs = np.linspace(1.0 / n, 1.0, n_points)
    ks = np.maximum(1, (fracs * n).astype(int))
    accs = np.array([y_sorted[:k].mean() for k in ks])
    mask = fracs >= min_frac
    fracs, accs = fracs[mask], accs[mask]
    area = float(np.sum((accs[1:] + accs[:-1]) * 0.5 * np.diff(fracs)))
    return area, fracs, accs


def _run_lr_cv(X, y, n_splits=5, seed=42):
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    y_true, y_prob = [], []
    for tr, va in skf.split(X, y):
        scaler = StandardScaler()
        Xtr = scaler.fit_transform(X[tr])
        Xva = scaler.transform(X[va])
        model = LogisticRegression(solver="lbfgs", max_iter=5000,
                                   random_state=seed)
        model.fit(Xtr, y[tr])
        y_prob.extend(model.predict_proba(Xva)[:, 1])
        y_true.extend(y[va])
    return np.array(y_true), np.array(y_prob)


# ---------------------------------------------------------------------------
# Table computation
# ---------------------------------------------------------------------------
def compute_table(results: dict[str, dict]):
    bench = pd.read_csv(rev1.TRUTH_CSV)
    bench = bench.drop_duplicates("compound_identifier").reset_index(drop=True)
    bench["compound_identifier"] = bench["compound_identifier"].astype(str)

    n_q = len(bench)
    snr_mat = np.full((n_q, len(GAMMAS)), np.nan)
    score = pd.to_numeric(bench["entropy_dist"], errors="coerce").values
    rank = pd.to_numeric(bench["entropy_rank"], errors="coerce").values
    correct = (rank == 1).astype(int)
    similarity = pd.to_numeric(bench["entropy_top1_similarity"],
                               errors="coerce").values
    published_snr = pd.to_numeric(bench["entropy_snr"],
                                  errors="coerce").values
    valid = np.zeros(n_q, dtype=bool)

    for i, qid in enumerate(bench["compound_identifier"]):
        rec = results.get(qid)
        if rec is None:
            continue
        scores = rec["scores"].astype(np.float64)
        top = int(rec["top1_pos"])
        mask = np.ones(len(scores), dtype=bool)
        mask[top] = False
        bg = scores[mask]
        dist = rec["dist"].astype(np.float64)
        top1_score = float(rec["top1_score"])
        valid[i] = True

        for j, g in enumerate(GAMMAS):
            if abs(g - REF_GAMMA) < 1e-9 and np.isfinite(published_snr[i]):
                snr_mat[i, j] = float(published_snr[i])
            else:
                try:
                    snr_mat[i, j] = round(float(weighted_sem_snr(
                        s_target=top1_score,
                        background_scores=bg,
                        background_distances=dist,
                        gamma=float(g),
                    )["snr"]), 6)
                except Exception:
                    pass

    y = correct[valid]
    score_v = score[valid]
    rank_v = rank[valid]
    sim_v = similarity[valid]
    snr_v = snr_mat[valid, :]
    print(f"Queries scored: {valid.sum():,}/{n_q:,}")

    # Score-only baseline is identical across gamma.
    yt, yp = _run_lr_cv(score_v[:, None], y)
    score_only_auc = roc_auc_score(yt, yp)

    rows = []
    for j, g in enumerate(GAMMAS):
        snr = snr_v[:, j]
        ok = np.isfinite(snr)
        if ok.sum() < 20:
            continue
        yy = y[ok]
        ss = snr[ok]
        snr_plot = np.log10(1.0 + ss)

        cum_auc, _, _ = cumulative_curve(yy, ss)

        yt, yp = _run_lr_cv(snr_plot[:, None], yy)
        snr_auc = roc_auc_score(yt, yp)

        X_both = np.column_stack([score_v[ok], snr_plot])
        yt, yp = _run_lr_cv(X_both, yy)
        both_auc = roc_auc_score(yt, yp)
        delta_auc = both_auc - score_only_auc

        wrong = (rank_v[ok] > 1) & np.isfinite(sim_v[ok])
        if wrong.sum() > 10:
            rho, _ = spearmanr(snr_plot[wrong], sim_v[ok][wrong])
        else:
            rho = np.nan

        rows.append({
            "gamma": g,
            "cumulative_accuracy_auc": round(cum_auc, 6),
            "snr_only_roc_auc": round(float(snr_auc), 6),
            "delta_auc_score_plus_snr": round(float(delta_auc), 6),
            "structural_similarity_rho": round(float(rho), 6)
            if np.isfinite(rho) else "",
        })
        print(f"gamma={g:g}: cum_auc={cum_auc:.4f} "
              f"snr_auc={snr_auc:.4f} dAUC={delta_auc:+.4f} "
              f"rho={rho:+.4f}")

    return pd.DataFrame(rows), score_only_auc


def save_table_image(df: pd.DataFrame, out_png: str, out_pdf: str,
                     out_svg: str, n_queries: int):
    plt = rev1.plt
    fig, ax = plt.subplots(figsize=(9.8, 3.3))
    ax.axis("off")

    headers = [
        "γ",
        "Cumulative accuracy AUC\n(Fig 2D)",
        "SNR-only ROC AUC\n(Fig 2E)",
        "Score+SNR gain ΔAUC\n(Fig 2E)",
        "Structural similarity ρ\n(Fig 2H)",
    ]
    cell_text = []
    for _, r in df.iterrows():
        cell_text.append([
            f"{r['gamma']:.2f}",
            f"{r['cumulative_accuracy_auc']:.4f}",
            f"{r['snr_only_roc_auc']:.4f}",
            f"{r['delta_auc_score_plus_snr']:+.4f}",
            f"{r['structural_similarity_rho']:+.3f}"
            if str(r["structural_similarity_rho"]) != "" else "—",
        ])

    table = ax.table(cellText=cell_text, colLabels=headers,
                     loc="center", cellLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(9.5)
    table.scale(1.0, 1.9)
    for j in range(len(headers)):
        cell = table[0, j]
        cell.set_facecolor("#e6e6e6")
        cell.set_text_props(fontweight="bold")
    for j in range(len(headers)):
        table[0, j].set_height(0.22)
        table[0, j].set_width(0.12 if j == 0 else 0.22)

    fig.text(0.5, 0.035,
             f"Entropy, Morgan, MassSpecGym ±5 Da (n = {n_queries:,}); "
             "AUC columns are dimensionless; ρ is Spearman.",
             ha="center", va="bottom", fontsize=8.5, color="#555555")
    for path, kw in ((out_png, {"dpi": 600}), (out_pdf, {}),
                     (out_svg, {})):
        fig.savefig(path, bbox_inches="tight", **kw)
        print(f"Saved: {path}")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Revision Table 1: four S3NR metrics for six gamma values.")
    parser.add_argument("--workers", type=int, default=20)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--out-png", default=OUT_PNG)
    parser.add_argument("--out-pdf", default=OUT_PDF)
    parser.add_argument("--out-svg", default=OUT_SVG)
    args = parser.parse_args(argv)

    results = collect_query_stats(workers=args.workers, limit=args.limit)
    table, score_only_auc = compute_table(results)
    print(table.to_string(index=False))
    print(f"Score-only baseline AUC: {score_only_auc:.4f}")

    if args.limit:
        print(f"WARNING: --limit {args.limit} was used; the table "
              "is based on the partial analysis.")
    save_table_image(table, args.out_png, args.out_pdf, args.out_svg,
                     n_queries=len(pd.read_csv(rev1.TRUTH_CSV)))


if __name__ == "__main__":
    main()
