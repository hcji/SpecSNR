#!/usr/bin/env python3
"""
MassSpecGym vs NIST23 Library Spectral Benchmark
=========================================================
Benchmark 7 spectral distance/similarity methods by matching each
MassSpecGym query against the NIST23 preprocessed spectral library
(preprocessed_spectrums.npy, 779,844 spectra; 存放于 DeepMASS2 处理目录).

Candidate filtering:
  1. Adduct must match exactly between query and library entry
  2. Precursor m/z within ±1 Da, ±5 Da, or ±10 Da

Outputs three CSV summary tables (one per tolerance) under:
  D:\\MassSNR\\scripts\\output\\MassSpecGym_Matching\\
"""

from __future__ import annotations

import bisect
import csv
import os
import random
import sys
import time
import warnings
from collections import defaultdict
from typing import Tuple

import numpy as np

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTPUT_DIR = os.path.join(BASE_DIR, "scripts", "output", "MassSpecGym_Matching")
os.makedirs(OUTPUT_DIR, exist_ok=True)

QUERY_FILE = os.path.join(BASE_DIR, "data", "MassSpecGym", "MassSpecGym1.5_query.tsv")
# NIST23 预处理器谱库（存放于 DeepMASS2 处理目录下）
LIBRARY_NPY = r"D:\DeepMASS2_Data_Processing\Datasets\preprocessed_spectrums.npy"

# Ensure the distance/ and mass_snr/ packages are importable
sys.path.insert(0, BASE_DIR)

# ---------------------------------------------------------------------------
# Imports from the SpecSNR packages
# ---------------------------------------------------------------------------
from distance.spectral_similarity import all_similarity as _all_similarity
from mass_snr._core import weighted_sem_snr as _compute_snr

# ---------------------------------------------------------------------------
# Optional: tqdm for progress bars
# ---------------------------------------------------------------------------
try:
    from tqdm import tqdm
    HAS_TQDM = True
except ImportError:
    HAS_TQDM = False
    def tqdm(iterable, **kwargs):
        return iterable

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
MS2_TOLERANCE_DA = 0.02          # MS2 peak matching tolerance (Da)
RANDOM_SEED = 42
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

# SNR parameters
SNR_GAMMA = 2.0

# Precursor m/z tolerances (Da) — three schemes
TOLERANCES = [1.0, 5.0, 10.0]

# Methods to benchmark
BENCHMARK_METHODS = [
    "entropy",
    "cosine",
    "euclidean",
    "manhattan",
    "chebyshev",
    "fidelity",
    "jaccard",
]

# ---------------------------------------------------------------------------
# 1. Query loading (TSV format, same as reference)
# ---------------------------------------------------------------------------

def parse_tsv(filepath: str) -> list[dict]:
    """Parse a MassSpecGym TSV file into a list of dicts."""
    rows = []
    with open(filepath, "r", encoding="utf-8") as f:
        reader = csv.reader(f, delimiter="\t")
        next(reader)  # skip header
        for row in reader:
            rec = {
                "identifier": row[0],
                "mzs": row[1],
                "intensities": row[2],
                "smiles": row[3],
                "full_inchikey": row[4],
                "short_inchikey": row[5],
                "formula": row[6],
                "precursor_formula": row[7],
                "parent_mass": float(row[8]) if row[8] else 0.0,
                "precursor_mz": float(row[9]) if row[9] else 0.0,
                "adduct": row[10],
                "instrument_type": row[11],
                "collision_energy": row[12],
                "fold": row[13],
                "simulation_challenge": row[14] if len(row) > 14 else "False",
            }
            rows.append(rec)
    n_missing_pmz = sum(1 for r in rows if r["precursor_mz"] <= 0.0)
    if n_missing_pmz > 0:
        print(f"  ⚠ {n_missing_pmz}/{len(rows)} records have missing or zero precursor_mz.")
    return rows


def peaks_from_query(rec: dict) -> np.ndarray:
    """Convert mzs/intensities strings from a query record to (n_peaks, 2) float32 array."""
    mzs = np.array([float(x) for x in rec["mzs"].split(",")], dtype=np.float32)
    ints = np.array([float(x) for x in rec["intensities"].split(",")], dtype=np.float32)
    return np.column_stack([mzs, ints])


# ---------------------------------------------------------------------------
# 2. Library loading (npy format — matchms Spectrum objects)
# ---------------------------------------------------------------------------

def load_library_metadata(npy_path: str) -> list[dict]:
    """Load lightweight metadata from the npy library without keeping full spectra in memory.

    Each npy element is a matchms Spectrum (or similar) supporting:
        .get("adduct")         → adduct string    e.g. "[M+H]+"
        .get("precursor_mz")   → float or None
        .get("inchikey")       → full InChIKey string
        .get("smiles")         → SMILES string
        .peaks.mz              → np.ndarray (m/z values)
        .peaks.intensities     → np.ndarray (intensity values)

    Returns a list of dicts: {adduct, precursor_mz, short_inchikey, smiles, orig_idx}.
    The full npy array is kept in memory for peak extraction on demand.
    """
    print(f"  Loading library from: {npy_path}")
    t0 = time.time()
    data = np.load(npy_path, allow_pickle=True)
    n_total = len(data)
    print(f"  Loaded {n_total:,} entries ({time.time() - t0:.1f}s)")

    metadata = []
    n_missing_adduct = 0
    n_missing_pmz = 0
    n_missing_ik = 0

    for i in tqdm(range(n_total), desc="  Extracting metadata", unit="entry",
                   ncols=120, disable=not HAS_TQDM):
        s = data[i]
        adduct = (s.get("adduct", "") or "").strip()
        precursor_mz = s.get("precursor_mz", None)
        inchikey = (s.get("inchikey", "") or "").strip()
        smiles = (s.get("smiles", "") or "").strip()

        if not adduct:
            n_missing_adduct += 1
        if precursor_mz is None or float(precursor_mz) <= 0.0:
            n_missing_pmz += 1
            precursor_mz = 0.0
        else:
            precursor_mz = float(precursor_mz)
        if not inchikey:
            n_missing_ik += 1

        short_ik = inchikey[:14] if inchikey else ""

        metadata.append({
            "adduct": adduct,
            "precursor_mz": precursor_mz,
            "short_inchikey": short_ik,
            "full_inchikey": inchikey,
            "smiles": smiles,
            "orig_idx": i,
        })

    print(f"  Metadata extracted: {len(metadata):,} entries")
    print(f"    Missing adduct:    {n_missing_adduct:,}")
    print(f"    Missing/zero pmz:  {n_missing_pmz:,}")
    print(f"    Missing inchikey:  {n_missing_ik:,}")

    # Keep the full data array for peak extraction later
    return metadata, data


# ---------------------------------------------------------------------------
# 3. Library indexes (adduct-aware)
# ---------------------------------------------------------------------------

def build_library_indexes(metadata: list[dict]) -> Tuple[dict, dict]:
    """Build adduct-based indexes for fast candidate lookup.

    Returns:
        adduct_pmz_sorted: dict[adduct] → list of (precursor_mz, lib_idx) sorted by pmz
        adduct_indices:    dict[adduct] → list of lib_idx (same order as pmz_sorted)
    """
    adduct_groups = defaultdict(list)

    for lib_idx, meta in enumerate(metadata):
        adduct_groups[meta["adduct"]].append(lib_idx)

    adduct_pmz_sorted = {}
    adduct_indices = {}

    for adduct, indices in adduct_groups.items():
        pmz_list = [(metadata[i]["precursor_mz"], i) for i in indices]
        pmz_list.sort(key=lambda x: x[0])
        adduct_pmz_sorted[adduct] = pmz_list
        adduct_indices[adduct] = [i for _, i in pmz_list]

    print(f"  Unique adducts in library: {len(adduct_groups)}")
    for adduct in sorted(adduct_groups.keys()):
        print(f"    {adduct or '(empty)':20s} → {len(adduct_groups[adduct]):,} entries")

    return adduct_pmz_sorted, adduct_indices


# ---------------------------------------------------------------------------
# 4. Candidate filtering (adduct first, then precursor m/z)
# ---------------------------------------------------------------------------

def filter_candidates(
    query_adduct: str,
    query_pmz: float,
    tolerance_da: float,
    adduct_pmz_sorted: dict,
) -> list[int]:
    """Filter library candidates: exact adduct match + precursor_mz window.

    Returns list of library indices (positions in metadata/full_npy).
    """
    if query_adduct not in adduct_pmz_sorted:
        return []

    pmz_sorted = adduct_pmz_sorted[query_adduct]

    lo = query_pmz - tolerance_da
    hi = query_pmz + tolerance_da

    mz_vals = [x[0] for x in pmz_sorted]
    left = bisect.bisect_left(mz_vals, lo)
    right = bisect.bisect_right(mz_vals, hi)

    return [pmz_sorted[i][1] for i in range(left, right)]


# ---------------------------------------------------------------------------
# 5. Peak extraction from npy library (on demand)
# ---------------------------------------------------------------------------

def peaks_from_library(lib_entry, full_npy: np.ndarray) -> np.ndarray:
    """Extract peaks from a matchms Spectrum in the npy array.

    Returns (n_peaks, 2) float32 array [mz, intensity], or empty (0,2) array.
    """
    s = full_npy[lib_entry["orig_idx"]]
    try:
        mz = s.peaks.mz.astype(np.float32)
        ints = s.peaks.intensities.astype(np.float32)
        return np.column_stack([mz, ints])
    except Exception:
        return np.zeros((0, 2), dtype=np.float32)


# ---------------------------------------------------------------------------
# 6. Similarity computation (reuses reference logic)
# ---------------------------------------------------------------------------

def compute_all_similarities(
    query_peaks: np.ndarray,
    candidate_lib_entries: list[dict],
    full_npy: np.ndarray,
    pbar: "tqdm | None" = None,
) -> dict[str, np.ndarray]:
    """Compute all similarity scores between a query and each candidate.

    Uses `all_similarity()` which computes all methods from one peak match.

    Returns:
        dict mapping method_name → np.ndarray of similarity scores [0, 1].
    """
    methods = BENCHMARK_METHODS
    n = len(candidate_lib_entries)
    all_scores = {m: np.zeros(n, dtype=np.float64) for m in methods}

    for j, lib_entry in enumerate(candidate_lib_entries):
        lib_peaks = peaks_from_library(lib_entry, full_npy)
        if len(lib_peaks) == 0:
            continue

        try:
            result = _all_similarity(
                spectrum_query=query_peaks,
                spectrum_library=lib_peaks,
                ms2_da=MS2_TOLERANCE_DA,
                need_clean_spectra=True,
                need_normalize_result=True,
            )
            for m in methods:
                all_scores[m][j] = float(result.get(m, 0.0))
        except Exception:
            pass

        if pbar is not None:
            pbar.update(1)

    return all_scores


# ---------------------------------------------------------------------------
# 7. Fingerprint cache (on demand, only for needed library entries)
# ---------------------------------------------------------------------------

def build_fingerprint_cache(
    metadata: list[dict],
    full_npy: np.ndarray,
    relevant_adducts: set[str],
) -> dict[int, np.ndarray]:
    """Pre-compute Morgan fingerprints for library entries whose adduct matches queries.

    Only fingerprints for entries with matching adducts are computed, significantly
    reducing the total cost vs computing for all 780k entries.

    Returns dict: lib_idx → fingerprint_array (2048-bit binary).
    """
    from mass_snr._fingerprint import smiles_to_fp as _smiles_to_fp

    # Collect indices of entries with relevant adducts
    needed_indices = [
        i for i, meta in enumerate(metadata)
        if meta["adduct"] in relevant_adducts
    ]

    print(f"  Pre-computing fingerprints for {len(needed_indices):,} library entries "
          f"(adducts: {relevant_adducts})...")
    t0 = time.time()

    fp_cache: dict[int, np.ndarray] = {}
    n_ok = 0
    n_fail = 0

    for lib_idx in tqdm(needed_indices, desc="  Pre-computing fingerprints",
                        unit="cmpd", ncols=120, disable=not HAS_TQDM):
        meta = metadata[lib_idx]
        smi = meta["smiles"]
        if not smi:
            n_fail += 1
            continue
        try:
            fp_cache[lib_idx] = _smiles_to_fp(smi, fp_type="morgan",
                                              radius=2, n_bits=2048)
            n_ok += 1
        except Exception:
            n_fail += 1

    print(f"  Fingerprints: {n_ok:,} OK, {n_fail:,} failed "
          f"({time.time() - t0:.1f}s)")
    return fp_cache


# ---------------------------------------------------------------------------
# 8. Correct hit detection
# ---------------------------------------------------------------------------

def find_correct_hits(
    candidate_lib_entries: list[dict],
    query_sik: str,
) -> list[int]:
    """Find positions within candidate list that match the query's short_inchikey."""
    hits = []
    for j, lib_entry in enumerate(candidate_lib_entries):
        if lib_entry["short_inchikey"] == query_sik:
            hits.append(j)
    return hits


# ---------------------------------------------------------------------------
# 9. SNR computation (reuses reference logic)
# ---------------------------------------------------------------------------

def compute_tanimoto_similarity(fp_a: np.ndarray, fp_b: np.ndarray) -> float:
    """Tanimoto similarity between two binary fingerprints."""
    inter = float(np.dot(fp_a, fp_b))
    union = float(np.sum(fp_a) + np.sum(fp_b) - inter)
    if union <= 0.0:
        return 1.0
    return inter / union


def compute_snr_for_top1(
    top1_idx: int,
    all_scores: np.ndarray,
    candidate_lib_entries: list[dict],
    fp_cache: dict[int, np.ndarray] | None = None,
):
    """Compute S³NR for the top-1 candidate against all background candidates."""
    n = len(candidate_lib_entries)
    if n < 2:
        return None, {}

    s_target = float(all_scores[top1_idx])

    # Background mask (exclude top-1)
    bg_mask = np.ones(n, dtype=bool)
    bg_mask[top1_idx] = False
    bg_scores = all_scores[bg_mask]
    n_bg = int(np.sum(bg_mask))

    n_fallback = 0
    ref_missing = False

    if fp_cache is not None:
        top1_lib_entry = candidate_lib_entries[top1_idx]
        # lib_idx in fp_cache uses the metadata index
        ref_fp = fp_cache.get(top1_lib_entry["_lib_idx"])
        if ref_fp is None:
            ref_missing = True
            n_fallback = n_bg
            bg_distances = np.clip(1.0 - bg_scores, 0.0, 1.0)
        else:
            bg_dists = np.zeros(n_bg, dtype=np.float64)
            for k, j in enumerate(np.where(bg_mask)[0]):
                lib_entry_j = candidate_lib_entries[j]
                fp_j = fp_cache.get(lib_entry_j["_lib_idx"])
                if fp_j is not None:
                    inter = float(np.dot(ref_fp, fp_j))
                    union = float(np.sum(ref_fp) + np.sum(fp_j) - inter)
                    bg_dists[k] = 1.0 - (inter / union) if union > 0 else 1.0
                else:
                    n_fallback += 1
                    bg_dists[k] = 1.0 - bg_scores[k]
            bg_distances = bg_dists
    else:
        # Fallback: use score-based pseudo-distance
        ref_missing = True
        n_fallback = n_bg
        bg_distances = np.clip(1.0 - bg_scores, 0.0, 1.0)

    try:
        result = _compute_snr(
            s_target=s_target,
            background_scores=bg_scores,
            background_distances=bg_distances,
            gamma=SNR_GAMMA,
        )
        return float(result["snr"]), {"ref_missing": ref_missing, "n_fallback": n_fallback}
    except Exception:
        return None, {"ref_missing": ref_missing, "n_fallback": n_fallback}


# ---------------------------------------------------------------------------
# 10. Main benchmark runner
# ---------------------------------------------------------------------------

def run_benchmark(
    queries: list[dict],
    metadata: list[dict],
    full_npy: np.ndarray,
    adduct_pmz_sorted: dict,
    filter_name: str,
    tolerance_da: float,
    output_csv: str,
    fp_cache: dict[int, np.ndarray] | None = None,
):
    """Run the full benchmark for one tolerance scheme.

    Queries whose adduct has no matching library entries are skipped.
    """
    methods = BENCHMARK_METHODS

    # Validate query precursor_mz
    n_missing_pmz = sum(
        1 for q in queries
        if q.get("precursor_mz", 0.0) <= 0.0
    )
    if n_missing_pmz > 0:
        print(f"  [{filter_name}] ⚠ {n_missing_pmz}/{len(queries)} queries have "
              f"missing/zero precursor_mz — skipped.")

    rows = []
    total = len(queries)
    total_saved = 0

    t_start = time.time()
    skipped_no_adduct = 0
    skipped_invalid_pmz = 0
    skipped_few_candidates = 0
    skipped_no_correct = 0
    total_comparisons = 0

    # Columns
    columns = ["compound_identifier", "inchikey", "smiles", "adduct",
               "precursor_mz", "num_candidates"]
    for method in methods:
        columns += [f"{method}_dist", f"{method}_rank", f"{method}_snr",
                    f"{method}_top1_smiles", f"{method}_top1_similarity"]

    # ── Resume support: read already-processed identifiers ──
    processed_ids = set()
    if os.path.exists(output_csv):
        with open(output_csv, "r", encoding="utf-8") as f:
            reader = csv.reader(f)
            prev_header = next(reader, None)
            for row in reader:
                if row:
                    processed_ids.add(row[0])
        csv_mode = "a"
        write_header = False
        n_resume = len(processed_ids)
        print(f"  [{filter_name}] Resuming: {n_resume:,} queries already processed, skipping them.")
    else:
        csv_mode = "w"
        write_header = True
        n_resume = 0

    csv_file = open(output_csv, csv_mode, encoding="utf-8", newline="")
    csv_writer = csv.writer(csv_file)
    if write_header:
        csv_writer.writerow(columns)

    def _flush_rows():
        if not rows:
            return
        for row in rows:
            csv_writer.writerow([row.get(c, "") for c in columns])
        csv_file.flush()
        rows.clear()

    # Main progress bar
    query_pbar = tqdm(
        enumerate(queries),
        total=total,
        desc=f"  [{filter_name}]",
        unit="query",
        ncols=120,
        disable=not HAS_TQDM,
    )

    for qi, query in query_pbar:
        query_peaks = peaks_from_query(query)
        query_pmz = query["precursor_mz"]
        query_sik = query["short_inchikey"]
        query_id = query["identifier"]
        query_adduct = query["adduct"].strip()
        query_smiles = query["smiles"]

        # ── Resume: skip already-processed queries ──
        if query_id in processed_ids:
            total_saved += 1  # count as saved for progress accuracy
            continue

        if len(query_peaks) == 0:
            continue

        if query_pmz <= 0.0:
            skipped_invalid_pmz += 1
            continue

        # ── Adduct match required ──
        if query_adduct not in adduct_pmz_sorted:
            skipped_no_adduct += 1
            continue

        # ── Filter candidates by adduct + precursor_mz window ──
        candidate_lib_indices = filter_candidates(
            query_adduct, query_pmz, tolerance_da, adduct_pmz_sorted
        )

        if len(candidate_lib_indices) < 2:
            skipped_few_candidates += 1
            continue

        # Build lightweight entry list (metadata + _lib_idx for fp_cache lookup)
        candidate_lib_entries = []
        for lib_idx in candidate_lib_indices:
            entry = dict(metadata[lib_idx])
            entry["_lib_idx"] = lib_idx
            candidate_lib_entries.append(entry)

        n_candidates = len(candidate_lib_entries)
        total_comparisons += n_candidates

        # ── Find correct hits ──
        correct_positions = find_correct_hits(candidate_lib_entries, query_sik)

        # Skip if correct structure is not among candidates
        if not correct_positions:
            skipped_no_correct += 1
            continue

        # ── Sub-progress bar for pairwise comparisons ──
        sub_desc = f"  [{filter_name}] Q{qi+1}/{total} ({n_candidates} cand.)"
        sub_pbar = tqdm(
            total=n_candidates,
            desc=sub_desc,
            unit="cmp",
            leave=False,
            ncols=120,
            disable=not HAS_TQDM,
        )

        # ── Compute all similarities ──
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            all_scores = compute_all_similarities(
                query_peaks, candidate_lib_entries, full_npy, pbar=sub_pbar
            )

        if sub_pbar is not None and HAS_TQDM:
            sub_pbar.close()

        row = {
            "compound_identifier": query_id,
            "inchikey": query_sik,
            "smiles": query_smiles,
            "adduct": query_adduct,
            "precursor_mz": query_pmz,
            "num_candidates": n_candidates,
        }

        has_correct = bool(correct_positions)

        # ── Per-method evaluation ──
        for method in methods:
            scores = all_scores[method]

            sorted_order = np.argsort(-scores)
            rankings = np.zeros(len(scores), dtype=int)
            for rank_pos, orig_idx in enumerate(sorted_order):
                rankings[orig_idx] = rank_pos + 1

            # Top-1
            top1_idx = sorted_order[0]
            top1_lib_entry = candidate_lib_entries[top1_idx]
            top1_smiles = top1_lib_entry["smiles"]

            # SNR
            snr, fb_info = compute_snr_for_top1(
                top1_idx=top1_idx,
                all_scores=scores,
                candidate_lib_entries=candidate_lib_entries,
                fp_cache=fp_cache,
            )

            top1_score = float(scores[top1_idx])
            row[f"{method}_dist"] = round(top1_score, 6)

            if has_correct:
                best_correct = min(correct_positions, key=lambda p: rankings[p])
                rank = int(rankings[best_correct])

                if rank == 1:
                    top1_similarity = 1.0
                elif fp_cache is not None:
                    fp_top1 = fp_cache.get(top1_lib_entry["_lib_idx"])
                    fp_true = fp_cache.get(
                        candidate_lib_entries[best_correct]["_lib_idx"]
                    )
                    if fp_top1 is not None and fp_true is not None:
                        top1_similarity = round(
                            compute_tanimoto_similarity(fp_top1, fp_true), 6
                        )
                    else:
                        top1_similarity = "N/A"
                else:
                    top1_similarity = "N/A"

                row[f"{method}_rank"] = rank
                row[f"{method}_top1_similarity"] = top1_similarity
            else:
                row[f"{method}_rank"] = "N/A"
                row[f"{method}_top1_similarity"] = "N/A"

            row[f"{method}_snr"] = round(snr, 4) if snr is not None else "N/A"
            row[f"{method}_top1_smiles"] = top1_smiles

        rows.append(row)
        total_saved += 1

        if len(rows) >= 100:
            _flush_rows()

    elapsed = time.time() - t_start
    print(f"\n  [{filter_name}] Completed! "
          f"Queries: {total_saved}/{total} evaluated, "
          f"{skipped_no_adduct} skipped (no matching library adduct), "
          f"{skipped_invalid_pmz} skipped (missing/zero pmz), "
          f"{skipped_few_candidates} skipped (<2 candidates), "
          f"{skipped_no_correct} skipped (correct structure not in candidates)")
    print(f"  [{filter_name}] Total comparisons: {total_comparisons:,}")
    print(f"  [{filter_name}] Total time: {elapsed:.0f}s "
          f"({elapsed/60:.1f} min)")

    _flush_rows()
    csv_file.close()

    if total_saved == 0:
        print(f"  [{filter_name}] No results to save.")
    else:
        print(f"  [{filter_name}] Saved {total_saved} rows → {output_csv}")


# ---------------------------------------------------------------------------
# 11. Summary statistics
# ---------------------------------------------------------------------------

def print_summary(csv_path: str, filter_name: str):
    """Print summary statistics from a benchmark CSV."""
    if not os.path.exists(csv_path):
        print(f"\n  [{filter_name}] File not found: {csv_path}")
        return

    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader)
        rows = list(reader)

    if not rows:
        print(f"\n  [{filter_name}] Empty file.")
        return

    print(f"\n{'='*80}")
    print(f"  Summary: {filter_name}  ({len(rows)} queries)")
    print(f"{'='*80}")

    methods = BENCHMARK_METHODS
    col_idx = {name: i for i, name in enumerate(header)}

    print(f"\n  {'Method':<25s} {'R@1':>8s} {'R@3':>8s} {'R@5':>8s} "
          f"{'R@10':>8s} {'MeanRank':>10s} {'MedianRank':>10s} "
          f"{'MeanSNR':>10s} {'MedianSNR':>10s} {'MeanSim':>10s}")
    print(f"  {'-'*25} {'-'*8} {'-'*8} {'-'*8} {'-'*8} "
          f"{'-'*10} {'-'*10} {'-'*10} {'-'*10} {'-'*10}")

    for method in methods:
        ranks = []
        snrs = []
        sims = []
        for row in rows:
            rank_col = f"{method}_rank"
            snr_col = f"{method}_snr"
            sim_col = f"{method}_top1_similarity"
            if rank_col in col_idx:
                r = row[col_idx[rank_col]]
                if r:
                    ranks.append(int(r))
            if snr_col in col_idx:
                s = row[col_idx[snr_col]]
                if s and s != "N/A":
                    snrs.append(float(s))
            if sim_col in col_idx:
                sim = row[col_idx[sim_col]]
                if sim and sim != "N/A":
                    sims.append(float(sim))

        if not ranks:
            continue

        r1 = sum(1 for r in ranks if r <= 1) / len(ranks) * 100
        r3 = sum(1 for r in ranks if r <= 3) / len(ranks) * 100
        r5 = sum(1 for r in ranks if r <= 5) / len(ranks) * 100
        r10 = sum(1 for r in ranks if r <= 10) / len(ranks) * 100
        mean_r = np.mean(ranks)
        median_r = np.median(ranks)

        mean_s = np.mean(snrs) if snrs else float("nan")
        median_s = np.median(snrs) if snrs else float("nan")

        mean_sim = np.mean(sims) if sims else float("nan")

        print(
            f"  {method:<25s} "
            f"{r1:7.1f}% "
            f"{r3:7.1f}% "
            f"{r5:7.1f}% "
            f"{r10:7.1f}% "
            f"{mean_r:10.1f} "
            f"{median_r:10.1f} "
            f"{mean_s:10.3f} "
            f"{median_s:10.3f} "
            f"{mean_sim:10.4f}"
        )

    print()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print("=" * 80)
    print("  MassSpecGym vs NIST23 Library Spectral Benchmark")
    print("=" * 80)

    # ── Load queries ──
    print("\n[1/5] Loading queries...")
    t0 = time.time()
    queries_all = parse_tsv(QUERY_FILE)
    print(f"  Queries: {len(queries_all):,}")
    query_adducts = set(q["adduct"].strip() for q in queries_all)
    print(f"  Query adducts: {sorted(query_adducts)}")
    print(f"  Time: {time.time() - t0:.1f}s")

    # ── Load library metadata + full npy ──
    print("\n[2/5] Loading library metadata & spectra...")
    t0 = time.time()
    metadata, full_npy = load_library_metadata(LIBRARY_NPY)
    print(f"  Total time: {time.time() - t0:.1f}s")

    # ── Build indexes ──
    print("\n[3/5] Building library indexes (adduct-aware)...")
    t0 = time.time()
    adduct_pmz_sorted, _ = build_library_indexes(metadata)
    print(f"  Time: {time.time() - t0:.1f}s")

    # ── Pre-compute fingerprints (only for matching adducts) ──
    print("\n[4/5] Pre-computing fingerprints...")
    t0 = time.time()
    fp_cache = build_fingerprint_cache(metadata, full_npy, query_adducts)
    print(f"  Time: {time.time() - t0:.1f}s")

    # ── Run benchmarks ──
    print("\n[5/5] Running benchmarks (3 tolerance schemes)...")

    for tol in TOLERANCES:
        filter_name = f"±{tol:.0f} Da"
        print(f"\n  ── Scheme: {filter_name} (adduct match + precursor m/z) ──")
        output_csv = os.path.join(OUTPUT_DIR, f"benchmark_{tol:.0f}Da.csv")
        run_benchmark(
            queries=queries_all,
            metadata=metadata,
            full_npy=full_npy,
            adduct_pmz_sorted=adduct_pmz_sorted,
            filter_name=filter_name,
            tolerance_da=tol,
            output_csv=output_csv,
            fp_cache=fp_cache,
        )

    # ── Print summaries ──
    print("\n" + "=" * 80)
    print("  Summary Statistics")
    print("=" * 80)

    for tol in TOLERANCES:
        print_summary(
            os.path.join(OUTPUT_DIR, f"benchmark_{tol:.0f}Da.csv"),
            f"±{tol:.0f} Da Filter (adduct match)"
        )

    print("\n" + "=" * 80)
    print("  Benchmark complete!")
    print(f"  Output directory: {OUTPUT_DIR}")
    print("=" * 80)


if __name__ == "__main__":
    main()
