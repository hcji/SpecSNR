#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""plot_revision_figure_2.py
=========================
Revision Figure 2: fingerprint comparison of S3NR in the Fig. 2D style
(MassSpecGym +-5 Da, entropy only).

The script runs the +-5 Da matching analysis for Morgan (default), RDF
and E3FP and draws the Fig. 2D-style cumulative top-1 accuracy curves for
the three fingerprints on one panel.  Analysis results stay in memory;
only the figure files are written.

Code dependencies:
  ./plot_revision_figure_1.py   shared library / query-map / peak helpers
  ../distance/                  spectrum cleaning, peak matching, entropy
  ../mass_snr/                  S3NR core (weighted_sem_snr)

Input data (read-only):
  ./_fingerprint_cache/   Morgan (r=2, 2048), RDF (3D, 150 bins), E3FP
                          (3D, 1024 bit) matrices for the 20,923 unique
                          candidate-pool SMILES (input asset, not produced
                          by this script).
  ../analysis/MassSpecGym_Matching/benchmark_5Da.csv
  ../analysis/MassSpecGym_Matching/_cache/
  ../data/MassSpecGym/MassSpecGym1.5_query.tsv

Outputs in this folder (figures only, no intermediate files):
  plot_revision_figure_2.png / .pdf / .svg

Examples
--------
  # full analysis (16 workers) and plot
  python plot_revision_figure_2.py

  # quick dependency/end-to-end test on the first 20 queries
  python plot_revision_figure_2.py --limit 20 --workers 4
"""

from __future__ import annotations

import argparse
import json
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

# Basic functions / paths already used by revision figure 1.
import plot_revision_figure_1 as rev1  # noqa: E402

from mass_snr._core import weighted_sem_snr  # noqa: E402

try:
    from tqdm import tqdm
    HAS_TQDM = True
except ImportError:                                   # pragma: no cover
    HAS_TQDM = False
    def tqdm(iterable, **kwargs):
        return iterable


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
FP_CACHE_DIR = os.path.join(SCRIPT_DIR, "_fingerprint_cache")
OUT_PNG = os.path.join(SCRIPT_DIR, "plot_revision_figure_2.png")
OUT_PDF = os.path.join(SCRIPT_DIR, "plot_revision_figure_2.pdf")
OUT_SVG = os.path.join(SCRIPT_DIR, "plot_revision_figure_2.svg")

FP_NAMES = ["morgan", "rdf", "e3fp"]
FP_LABELS = {
    "morgan": "Morgan (default)",
    "rdf": "RDF",
    "e3fp": "E3FP",
}
FP_COLORS = {
    "morgan": "#1f77b4",
    "rdf": "#2ca02c",
    "e3fp": "#d62728",
}
DEFAULT_GAMMA = 2.0


# ---------------------------------------------------------------------------
# Fingerprint matrix cache (Morgan / RDF / E3FP)
# ---------------------------------------------------------------------------
class FingerprintCache:
    """Read the per-SMILES descriptor matrices stored in this folder."""

    def __init__(self, cache_dir: str, lib_smiles: list[str] | None = None):
        with open(os.path.join(cache_dir, "smiles.json"),
                  "r", encoding="utf-8") as f:
            self.smiles = json.load(f)
        self.smi_to_row = {s: i for i, s in enumerate(self.smiles)}
        self.matrix = {
            name: np.load(os.path.join(cache_dir, f"{name}.npy"),
                          mmap_mode="r")
            for name in FP_NAMES
        }
        self.valid = {
            name: np.load(os.path.join(cache_dir, f"valid_{name}.npy"),
                          mmap_mode="r")
            for name in FP_NAMES
        }
        # lib index -> unique-SMILES row (robust to cache index ordering)
        self.lib_row = None
        if lib_smiles is not None:
            self.lib_row = np.full(len(lib_smiles), -1, dtype=np.int32)
            for i, smi in enumerate(lib_smiles):
                row = self.smi_to_row.get(smi)
                if row is not None:
                    self.lib_row[i] = row

    def rows_for(self, lib_indices) -> np.ndarray:
        return np.asarray(self.lib_row[np.asarray(lib_indices, dtype=np.int64)])

    @staticmethod
    def _sim_to_ref(mat: np.ndarray, ref: np.ndarray, name: str) -> np.ndarray:
        if name in ("morgan", "e3fp"):
            m = np.asarray(mat, dtype=np.int32)
            r = np.asarray(ref, dtype=np.int32)
            inter = np.einsum("ij,j->i", m, r)
            union = m.sum(axis=1) + int(r.sum()) - inter
            sim = np.zeros(len(m), dtype=np.float64)
            ok = union > 0
            sim[ok] = inter[ok] / union[ok]
            return sim
        # RDF: Ruzicka (continuous Tanimoto)
        m = np.asarray(mat, dtype=np.float64)
        r = np.asarray(ref, dtype=np.float64)
        inter = np.minimum(m, r).sum(axis=1)
        union = np.maximum(m, r).sum(axis=1)
        sim = np.zeros(len(m), dtype=np.float64)
        ok = union > 0
        sim[ok] = inter[ok] / union[ok]
        return sim

    def background_distances(self, rows: np.ndarray, top_pos: int,
                             bg_scores: np.ndarray, name: str):
        """Distances from the top-1 structure to every background candidate."""
        n = len(rows)
        bg_mask = np.ones(n, dtype=bool)
        bg_mask[top_pos] = False
        bg_pos = np.where(bg_mask)[0]
        fallback = np.clip(1.0 - bg_scores, 0.0, 1.0)

        ref_row = int(rows[top_pos])
        if ref_row < 0 or not bool(self.valid[name][ref_row]):
            return fallback, True, 1.0

        bg_rows = rows[bg_pos]
        ok = bg_rows >= 0
        if ok.any():
            ok[ok] = np.asarray(self.valid[name][bg_rows[ok]], dtype=bool)

        dist = fallback.copy()
        if ok.any():
            mat = np.asarray(self.matrix[name][bg_rows[ok]])
            ref = self.matrix[name][ref_row]
            sim = self._sim_to_ref(mat, ref, name)
            dist[ok] = np.clip(1.0 - sim, 0.0, 1.0)
        frac = 1.0 - float(ok.mean()) if len(ok) else 1.0
        return np.clip(dist, 0.0, 1.0), False, frac

    def similarity_between(self, lib_a: int, lib_b: int, name: str):
        ra = int(self.lib_row[lib_a])
        rb = int(self.lib_row[lib_b])
        if ra < 0 or rb < 0:
            return None
        if not bool(self.valid[name][ra]) or not bool(self.valid[name][rb]):
            return None
        a = self.matrix[name][ra]
        b = self.matrix[name][rb]
        if name in ("morgan", "e3fp"):
            aa = np.asarray(a, dtype=np.int32)
            bb = np.asarray(b, dtype=np.int32)
            inter = int(np.einsum("i,i->", aa, bb))
            union = int(aa.sum()) + int(bb.sum()) - inter
            return inter / union if union > 0 else 0.0
        aa = np.asarray(a, dtype=np.float64)
        bb = np.asarray(b, dtype=np.float64)
        union = float(np.maximum(aa, bb).sum())
        return float(np.minimum(aa, bb).sum() / union) if union > 0 else 0.0


# ---------------------------------------------------------------------------
# Analysis workers
# ---------------------------------------------------------------------------
_LIB = None
_FP = None
_QMAP = None
_PEAK_CACHE = {}


def _init_worker(cache_dir: str, fp_cache_dir: str):
    global _LIB, _FP, _QMAP, _PEAK_CACHE
    _LIB = rev1.Library(cache_dir)
    _FP = FingerprintCache(fp_cache_dir, _LIB.smiles)
    _QMAP = rev1.load_query_map()
    _PEAK_CACHE = {}


def _clean_lib_peaks(i: int):
    p = _PEAK_CACHE.get(i)
    if p is None:
        p = rev1.clean_spectrum(_LIB.peaks(i))
        _PEAK_CACHE[i] = p
    return p


def _score_query(qclean: np.ndarray, cand: list[int]) -> np.ndarray:
    """Entropy similarity of the query against every candidate."""
    n = len(cand)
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
    return scores


def _eval_query(identifier: str, q: dict, gamma: float):
    cand = _LIB.candidates(q["adduct"], q["pmz"], rev1.TOL)
    n = len(cand)
    if n < 2:
        return None, "few_candidates", n

    qraw = rev1.peaks_from_strings(q["mzs"], q["intensities"])
    qclean = rev1.clean_spectrum(qraw)
    if len(qclean) == 0:
        return None, "empty_query", n

    s = _score_query(qclean, cand)
    correct_positions = [
        j for j, lib_idx in enumerate(cand)
        if q["sik"] and _LIB.sik[lib_idx] == q["sik"]
    ]
    has_correct = bool(correct_positions)
    rows = _FP.rows_for(cand)

    order = np.argsort(-s)
    rankings = np.empty(n, dtype=np.int64)
    rankings[order] = np.arange(1, n + 1)
    top_pos = int(order[0])
    top1_lib = int(cand[top_pos])
    top1_smiles = _LIB.smiles[top1_lib]
    top1_score = float(s[top_pos])

    bg_mask = np.ones(n, dtype=bool)
    bg_mask[top_pos] = False
    bg_scores = s[bg_mask]

    if has_correct:
        best_correct = min(correct_positions, key=lambda p: rankings[p])
        rank = int(rankings[best_correct])
    else:
        best_correct = None
        rank = -1
    correct = int(rank == 1)

    long_rows = []
    for fp in FP_NAMES:
        dist, _ref_missing, _fallback_frac = _FP.background_distances(
            rows, top_pos, bg_scores, fp)
        try:
            snr = float(weighted_sem_snr(
                s_target=top1_score,
                background_scores=bg_scores,
                background_distances=dist,
                gamma=float(gamma),
            )["snr"])
        except Exception:
            snr = float("nan")

        if best_correct is None:
            sim = None
        elif rank == 1:
            sim = 1.0
        else:
            sim = _FP.similarity_between(
                top1_lib, int(cand[best_correct]), fp)

        long_rows.append({
            "fingerprint": fp,
            "method": "entropy",
            "compound_identifier": identifier,
            "inchikey": q["sik"],
            "smiles": q["smiles"],
            "adduct": q["adduct"],
            "precursor_mz": q["pmz"],
            "num_candidates": n,
            "score": round(top1_score, 6),
            "rank": rank if rank >= 0 else "",
            "correct": correct,
            "snr": round(snr, 6) if np.isfinite(snr) else "",
            "similarity": round(sim, 6) if sim is not None else "",
            "top1_smiles": top1_smiles,
        })
    return long_rows, "ok", n


def _query_worker(task):
    from collections import defaultdict

    identifiers, gamma = task
    rows = []
    statuses = defaultdict(int)
    for identifier in identifiers:
        q = _QMAP.get(identifier)
        if q is None:
            statuses["missing_query"] += 1
            continue
        try:
            out, status, _n = _eval_query(identifier, q, gamma)
        except Exception:
            statuses["exception"] += 1
            continue
        statuses[status] += 1
        if out:
            rows.extend(out)
    return rows, dict(statuses)


# ---------------------------------------------------------------------------
# Analysis driver (results stay in memory)
# ---------------------------------------------------------------------------
def run_analysis(fp_cache_dir: str, workers: int, limit: int | None,
                 gamma: float, chunk_size: int = 5) -> pd.DataFrame:
    if not os.path.isdir(fp_cache_dir):
        raise SystemExit(
            f"Fingerprint cache not found: {fp_cache_dir}\n"
            "It is the local input asset ./_fingerprint_cache with the "
            "Morgan/RDF/E3FP matrices.")
    if not os.path.exists(rev1.TRUTH_CSV):
        raise SystemExit(f"Benchmark CSV not found: {rev1.TRUTH_CSV}")

    truth = pd.read_csv(rev1.TRUTH_CSV, usecols=["compound_identifier"])
    ids = list(dict.fromkeys(truth["compound_identifier"].astype(str)))
    if limit:
        ids = ids[:limit]
    print(f"Queries: {len(ids):,}")
    print(f"Fingerprints: {FP_NAMES}")
    print(f"Method: entropy; gamma={gamma:g}")
    print(f"Workers: {workers}")

    t0 = time.time()
    rows = []
    statuses = {}
    ctx = mp.get_context("spawn")
    with ctx.Pool(processes=workers, initializer=_init_worker,
                  initargs=(rev1.CACHE_DIR, fp_cache_dir)) as pool:
        chunks = [ids[i:i + chunk_size]
                  for i in range(0, len(ids), chunk_size)]
        it = pool.imap_unordered(
            _query_worker, [(ch, gamma) for ch in chunks])
        for out, st in tqdm(it, total=len(chunks), desc="  queries",
                            unit="chunk", disable=not HAS_TQDM):
            rows.extend(out)
            for k, v in st.items():
                statuses[k] = statuses.get(k, 0) + v

    print(f"Analysed {len(rows):,} rows in {time.time() - t0:.0f}s; "
          f"statuses={statuses}")
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Fig. 2D-style plot
# ---------------------------------------------------------------------------
def cumulative_curve(y, vals, min_frac=0.05, n_points=200):
    """Same cumulative-accuracy logic as the original Fig. 2D code."""
    y = np.asarray(y, dtype=float)
    vals = np.asarray(vals, dtype=float)
    order = np.argsort(-vals)
    y_sorted = y[order]
    n = len(y_sorted)
    fracs = np.linspace(1.0 / n, 1.0, n_points)
    ks = np.maximum(1, (fracs * n).astype(int))
    accs = np.array([y_sorted[:k].mean() for k in ks])
    mask = fracs >= min_frac
    return fracs[mask], accs[mask], float(y.mean())


def plot_results(df: pd.DataFrame, out_png: str, out_pdf: str,
                 out_svg: str, min_frac: float = 0.05):
    from sklearn.metrics import roc_auc_score

    df = df[(df["method"] == "entropy")
            & df["fingerprint"].isin(FP_NAMES)].copy()
    df["snr"] = pd.to_numeric(df["snr"], errors="coerce")
    df = df.dropna(subset=["snr"])

    bench = pd.read_csv(rev1.TRUTH_CSV)
    bench = bench.drop_duplicates("compound_identifier")
    base = pd.DataFrame({
        "compound_identifier": bench["compound_identifier"].astype(str),
        "correct": (pd.to_numeric(bench["entropy_rank"],
                                  errors="coerce") == 1).astype(int),
        "morgan_snr": pd.to_numeric(bench["entropy_snr"],
                                    errors="coerce"),
    }).dropna(subset=["morgan_snr"]).set_index("compound_identifier")

    plt = rev1.plt
    fig, ax = plt.subplots(figsize=(6.2, 4.6))
    fig.subplots_adjust(left=0.115, right=0.965, bottom=0.16, top=0.93)

    overall = float(base["correct"].mean())

    for fp in FP_NAMES:
        if fp == "morgan":
            snr = base["morgan_snr"]
        else:
            s = df[df["fingerprint"] == fp][
                ["compound_identifier", "snr"]].copy()
            s = s.drop_duplicates("compound_identifier").set_index(
                "compound_identifier")
            snr = base.join(s["snr"], how="left")["snr"]
        sub = pd.DataFrame({
            "snr": snr.values,
            "correct": base["correct"].values,
        }).dropna()
        if len(sub) < 100:
            print(f"  Skip {fp}: only {len(sub)} rows")
            continue

        fracs, accs, _overall = cumulative_curve(
            sub["correct"].values, sub["snr"].values, min_frac=min_frac)
        auc = roc_auc_score(sub["correct"].astype(int), sub["snr"])
        lw = 2.7 if fp == "morgan" else 2.1
        ax.plot(fracs, accs, color=FP_COLORS[fp], linewidth=lw,
                label=f"{FP_LABELS[fp]}  (AUC {auc:.3f})",
                zorder=4 if fp == "morgan" else 3)
        print(f"{fp:7s} n={len(sub)} AUC={auc:.4f} "
              f"median S3NR={np.median(sub['snr']):.3f}")

    ax.axhline(overall, color="grey", linewidth=1.0, linestyle="--",
               label=f"Overall ({overall:.1%})", zorder=1)
    ax.set_xlabel("Fraction of queries selected "
                  "(most significant first)", fontsize=10.5,
                  fontweight="bold")
    ax.set_ylabel("Top-1 Accuracy", fontsize=10.5, fontweight="bold")
    ax.set_xlim(min_frac, 1.0)
    # Keep the original Fig. 2D y-axis range unchanged.
    ax.set_ylim(0.55, 1.0)
    ax.legend(loc="lower left", fontsize=8.6, frameon=True,
              facecolor="white", edgecolor="#cccccc", framealpha=0.88)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(labelsize=8.5)
    ax.text(0.985, 0.02, f"entropy; n={int(base.shape[0]):,} queries",
            transform=ax.transAxes, ha="right", va="bottom",
            fontsize=8, color="#555555")

    for path in (out_png, out_pdf, out_svg):
        fig.savefig(path, bbox_inches="tight", dpi=600)
        print(f"Saved: {path}")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Revision Figure 2: fingerprint comparison of S3NR "
                    "(Fig. 2D style).")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--gamma", type=float, default=DEFAULT_GAMMA)
    parser.add_argument("--out-png", default=OUT_PNG)
    parser.add_argument("--out-pdf", default=OUT_PDF)
    parser.add_argument("--out-svg", default=OUT_SVG)
    args = parser.parse_args(argv)

    df = run_analysis(
        fp_cache_dir=FP_CACHE_DIR,
        workers=args.workers,
        limit=args.limit,
        gamma=args.gamma,
    )
    if args.limit:
        print(f"WARNING: --limit {args.limit} was used; the figure "
              "is based on the partial analysis.")
    plot_results(
        df=df,
        out_png=args.out_png,
        out_pdf=args.out_pdf,
        out_svg=args.out_svg,
    )


if __name__ == "__main__":
    main()
