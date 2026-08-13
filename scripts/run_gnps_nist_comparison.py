#!/usr/bin/env python3
"""
GNPS-pseudo vs NIST2023 Spectral Comparison
============================================
Uses distance/spectral_similarity.py for entropy & cosine similarity.
Cached NIST metadata avoids repeated 3.4 GB loads.

Strategy:
  1. Load cached NIST InChIKey index + light metadata (parent_mass, precursor_mz)
  2. Parse GNPS-pseudo MGF (including ionmode, adduct, precursor_mz)
  3. Filter by InChIKey first-14 + ionmode + (adduct | precursor_mz) + parent_mass delta < 0.2 Da
  4. Collect the minimal set of NIST indices that need spectral comparison
  5. Load only needed NIST spectra and compute similarities
  6. Save results table with paired spectra

Prerequisite (one-time):
    conda activate deepmass
    python scripts/build_nist_cache.py

Usage:
    conda activate deepmass
    python scripts/gnps_nist_comparison.py                 # full run
    python scripts/gnps_nist_comparison.py --max 500       # test
"""

import argparse
import csv
import json
import os
import sys
import time
import pickle
from collections import defaultdict
from typing import Dict, List, Optional, Tuple

import numpy as np

# ── Paths ──
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)
from distance import spectral_similarity

GNPS_MGF  = os.path.join(BASE_DIR, "analysis", "GNPS_deepmass", "GNPS-pseudo.mgf")
# 注: NIST23 预处理谱库实际存放于 DeepMASS2_Data_Processing 目录
# (与 run_massspecgym_matching.py 共用同一 npy, 779,844 谱)
NIST_NPY  = r"D:\DeepMASS2_Data_Processing\Datasets\preprocessed_spectrums.npy"
OUTPUT_DIR = os.path.join(BASE_DIR, "analysis", "GNPS_vs_NIST23")
os.makedirs(OUTPUT_DIR, exist_ok=True)

NIST_INDEX_PKL  = os.path.join(OUTPUT_DIR, "nist_index.pkl")
NIST_META_PKL   = os.path.join(OUTPUT_DIR, "nist_metadata_cache.pkl")
RESULTS_CSV     = os.path.join(OUTPUT_DIR, "gnps_nist_overlap.csv")
RESULTS_JSON    = os.path.join(OUTPUT_DIR, "gnps_nist_overlap.json")
SPECTRA_PKL     = os.path.join(OUTPUT_DIR, "overlap_spectra.pkl")

PARENT_MASS_DELTA = 0.2      # Da
MS2_TOLERANCE     = 0.02     # Da for peak matching

# =============================================================================
# 1. MGF Parser
# =============================================================================

def parse_mgf_spectra(filepath: str, max_compounds: int = None) -> List[dict]:
    """Parse GNPS-pseudo MGF: compound_name, inchikey, parent_mass, precursor_mz, peaks."""
    spectra = []
    cur, cur_peaks = {}, []
    print(f"Parsing: {filepath}")
    t0 = time.time()
    with open(filepath, "r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if s.startswith("BEGIN IONS"):
                cur, cur_peaks = {}, []
            elif s.startswith("COMPOUND_NAME="):
                cur["compound_name"] = s.split("=", 1)[1]
            elif s.startswith("ANNOTATION_INCHIKEY="):
                cur["inchikey"] = s.split("=", 1)[1]
            elif s.startswith("PARENT_MASS="):
                try:    cur["parent_mass"] = float(s.split("=", 1)[1])
                except ValueError: pass
            elif s.startswith("PRECURSOR_MZ="):
                try:    cur["precursor_mz"] = float(s.split("=", 1)[1])
                except ValueError: pass
            elif s.startswith("ADDUCT="):
                cur["adduct"] = s.split("=", 1)[1]
            elif s.startswith("IONMODE="):
                cur["ionmode"] = s.split("=", 1)[1]
            elif s.startswith("END IONS"):
                if cur.get("inchikey") and cur_peaks:
                    cur["peaks"] = cur_peaks
                    spectra.append(cur)
                    if max_compounds and len(spectra) >= max_compounds:
                        break
                cur, cur_peaks = {}, []
            elif cur and s and not s.startswith(("CHARGE=","CHALLENGE=",
                    "SUSPECT_NEIGHBOR=","PREDICTION","ANNOTATION_","FORMULA=")):
                parts = s.split()
                if len(parts) >= 2:
                    try: cur_peaks.append((float(parts[0]), float(parts[1])))
                    except ValueError: pass
    print(f"  {len(spectra):,} spectra ({time.time()-t0:.1f}s)")
    sys.stdout.flush()
    return spectra


# =============================================================================
# 2. NIST index helpers
# =============================================================================

def load_or_build_nist_index(npy_path: str, cache_path: str) -> Dict[str, List[int]]:
    """InChIKey first-14 → list of NIST indices."""
    if os.path.exists(cache_path):
        print(f"Loading cached NIST index: {cache_path}")
        t0 = time.time()
        with open(cache_path, "rb") as f:
            idx = pickle.load(f)
        print(f"  {len(idx):,} prefixes ({time.time()-t0:.1f}s)")
        sys.stdout.flush()
        return idx
    print(f"Building NIST InChIKey index (one-time, ~80s) ...")
    t0 = time.time()
    data = np.load(npy_path, allow_pickle=True)
    print(f"  Loaded {len(data):,} spectra ({time.time()-t0:.0f}s)")
    sys.stdout.flush()
    idx = defaultdict(list)
    n_miss = 0
    for i in range(len(data)):
        if (i+1) % 200000 == 0:
            print(f"  Indexing: {i+1:,}/{len(data):,} ...")
            sys.stdout.flush()
        ik = data[i].get("inchikey", "")
        if ik and len(ik) >= 14:
            idx[ik[:14].upper()].append(i)
        else:
            n_miss += 1
    print(f"  Built: {len(idx):,} prefixes, {n_miss:,} without IK ({time.time()-t0:.0f}s)")
    with open(cache_path, "wb") as f:
        pickle.dump(dict(idx), f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"  Cached: {cache_path}")
    sys.stdout.flush()
    return dict(idx)


def load_nist_metadata(cache_path: str, npy_path: str) -> List[dict]:
    """Load light metadata list (inchikey, parent_mass, precursor_mz, ionmode, adduct).
    
    Auto-rebuilds cache if it's missing or from an older version without ionmode/adduct.
    """
    def _build():
        print(f"Building NIST metadata cache from {npy_path} ...")
        t0 = time.time()
        data = np.load(npy_path, allow_pickle=True)
        print(f"  Loaded {len(data):,} spectra ({time.time()-t0:.0f}s)")
        sys.stdout.flush()
        meta = []
        for i in range(len(data)):
            if (i+1) % 200000 == 0:
                print(f"  Extracting: {i+1:,}/{len(data):,} ...")
                sys.stdout.flush()
            s = data[i]
            meta.append({
                "inchikey": s.get("inchikey", ""),
                "parent_mass": s.get("parent_mass", None),
                "precursor_mz": s.get("precursor_mz", None),
                "ionmode": s.get("ionmode", ""),
                "adduct": s.get("adduct", ""),
            })
        with open(cache_path, "wb") as f:
            pickle.dump(meta, f, protocol=pickle.HIGHEST_PROTOCOL)
        print(f"  Saved: {cache_path} ({os.path.getsize(cache_path)/1024**2:.1f} MB, {time.time()-t0:.0f}s)")
        sys.stdout.flush()
        return meta

    if os.path.exists(cache_path):
        print(f"Loading NIST metadata: {cache_path}")
        t0 = time.time()
        with open(cache_path, "rb") as f:
            meta = pickle.load(f)
        # Check if cache has the required fields (v2: includes ionmode/adduct)
        if meta and "ionmode" in meta[0]:
            print(f"  {len(meta):,} entries ({time.time()-t0:.1f}s)")
            sys.stdout.flush()
            return meta
        else:
            print(f"  Cache is v1 (missing ionmode/adduct), rebuilding ...")
    
    return _build()


# =============================================================================
# 3. Spectral similarity wrappers (using distance/spectral_similarity.py)
# =============================================================================

def spectrum_to_array(peaks: List[Tuple[float, float]]) -> np.ndarray:
    """Convert [(mz, intensity), ...] → (n, 2) float32 array."""
    return np.array(peaks, dtype=np.float32)


def compute_entropy_sim(spec_a: np.ndarray, spec_b: np.ndarray) -> float:
    """Entropy similarity [0,1] using distance/spectral_similarity."""
    return float(spectral_similarity.similarity(
        spectrum_query=spec_a, spectrum_library=spec_b,
        method="entropy", ms2_da=MS2_TOLERANCE,
        need_clean_spectra=True, need_normalize_result=True))


def compute_cosine_sim(spec_a: np.ndarray, spec_b: np.ndarray) -> float:
    """Cosine similarity [0,1] using distance/spectral_similarity."""
    return float(spectral_similarity.similarity(
        spectrum_query=spec_a, spectrum_library=spec_b,
        method="cosine", ms2_da=MS2_TOLERANCE,
        need_clean_spectra=True, need_normalize_result=True))


# =============================================================================
# 4. Main
# =============================================================================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--max", type=int, default=None)
    args = parser.parse_args()

    print("=" * 70)
    print("GNPS-pseudo vs NIST2023 Spectral Comparison")
    print(f"MS2 tolerance: {MS2_TOLERANCE} Da  |  Parent mass delta: {PARENT_MASS_DELTA} Da")
    print("=" * 70)
    sys.stdout.flush()

    # ── Step 1: Parse GNPS-pseudo ──
    print("\n[1/5] Parsing GNPS-pseudo MGF ...")
    sys.stdout.flush()
    gnps_all = parse_mgf_spectra(GNPS_MGF, max_compounds=args.max)

    # ── Step 2: Load NIST index + metadata (cached) ──
    print("\n[2/5] Loading NIST index + metadata ...")
    sys.stdout.flush()
    nist_index = load_or_build_nist_index(NIST_NPY, NIST_INDEX_PKL)
    nist_meta = load_nist_metadata(NIST_META_PKL, NIST_NPY)

    # ── Step 3: Filter by InChIKey + ionmode + (adduct|precursor_mz) + parent_mass ──
    print(f"\n[3/5] Filtering {len(gnps_all):,} GNPS compounds by InChIKey + ionmode + (adduct|precursor_mz) + parent_mass ...")
    sys.stdout.flush()
    t0 = time.time()

    candidate_pairs: List[Tuple[int, int]] = []  # (gnps_idx, nist_idx)
    n_ik_ok = 0; n_no_ik = 0; n_pm_ok = 0; n_pm_fail = 0

    for gi, gnps in enumerate(gnps_all):
        if (gi+1) % 5000 == 0 or gi < 5:
            elapsed = time.time() - t0
            rate = (gi+1)/elapsed if elapsed > 0 else 0
            print(f"  [{gi+1:6d}/{len(gnps_all)}] {gnps['compound_name']}  |  "
                  f"{rate:.0f}/s  ik_ok={n_ik_ok} match={n_pm_ok} fail={n_pm_fail} no_ik={n_no_ik}")
            sys.stdout.flush()

        ik = gnps.get("inchikey", "")
        if not ik or len(ik) < 14:
            n_no_ik += 1; continue
        prefix = ik[:14].upper()
        nist_ids = nist_index.get(prefix, [])
        if not nist_ids:
            n_no_ik += 1; continue
        n_ik_ok += 1

        g_pm = gnps.get("parent_mass"); g_pz = gnps.get("precursor_mz")
        g_mass = g_pm if g_pm is not None else g_pz
        g_ion = (gnps.get("ionmode", "") or "").strip().lower()
        g_adduct = (gnps.get("adduct", "") or "").strip().lower()
        has_match = False
        for nid in nist_ids:
            nm = nist_meta[nid]
            n_pm = nm.get("parent_mass"); n_pz = nm.get("precursor_mz")
            n_mass = n_pm if n_pm is not None else n_pz
            n_ion = (nm.get("ionmode", "") or "").strip().lower()
            n_adduct = (nm.get("adduct", "") or "").strip().lower()

            # 1. Ion mode must match (if both have it)
            if g_ion and n_ion and g_ion != n_ion:
                continue

            # 2. Parent mass delta < threshold
            if g_mass is not None and n_mass is not None:
                if abs(g_mass - n_mass) > PARENT_MASS_DELTA:
                    continue
            else:
                continue  # can't verify without mass info

            # 3. Adduct OR precursor_mz must be consistent
            adduct_ok = (g_adduct and n_adduct and g_adduct == n_adduct)
            precursor_ok = (g_pz is not None and n_pz is not None
                            and abs(g_pz - n_pz) <= PARENT_MASS_DELTA)
            if not (adduct_ok or precursor_ok):
                continue

            candidate_pairs.append((gi, nid))
            has_match = True
        if has_match:
            n_pm_ok += 1
        else:
            n_pm_fail += 1

    print(f"\n  Filtered ({time.time()-t0:.0f}s)")
    print(f"  InChIKey overlaps:           {n_ik_ok:,}")
    print(f"  No InChIKey match:           {n_no_ik:,}")
    print(f"  IK + ionmode + (adduct|precursor_mz) + parent_mass:  {n_pm_ok:,} → {len(candidate_pairs):,} spectrum pairs")
    print(f"  IK match, failed additional filters:                   {n_pm_fail:,}")
    sys.stdout.flush()

    if not candidate_pairs:
        print("\nNo overlapping spectra found!"); return

    # ── Step 4: Load only needed NIST spectra + compute similarities ──
    needed_nist = sorted(set(nid for _, nid in candidate_pairs))
    print(f"\n[4/5] Loading {len(needed_nist):,}/{len(nist_meta):,} needed NIST spectra ...")
    sys.stdout.flush()
    t0 = time.time()
    all_nist = np.load(NIST_NPY, allow_pickle=True)
    # Build light lookup: nist_idx → (mz_array, intensity_array) to avoid holding full Spectrum objects
    nist_peaks: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
    for nid in needed_nist:
        ns = all_nist[nid]
        try:
            nist_peaks[nid] = (ns.peaks.mz.astype(np.float32), ns.peaks.intensities.astype(np.float32))
        except AttributeError:
            nist_peaks[nid] = (np.array([], dtype=np.float32), np.array([], dtype=np.float32))
    # Also keep metadata for those needed indices (lightweight)
    nist_info: Dict[int, dict] = {}
    for nid in needed_nist:
        ns = all_nist[nid]
        nist_info[nid] = {
            "compound_name": ns.get("compound_name") or "",
            "inchikey": ns.get("inchikey") or "",
            "ionmode": ns.get("ionmode") or "",
            "adduct": ns.get("adduct") or "",
            "parent_mass": ns.get("parent_mass"),
            "precursor_mz": ns.get("precursor_mz"),
            "formula": ns.get("formula") or "",
            "smiles": ns.get("smiles") or "",
            "spectrum_id": ns.get("spectrum_id") or "",
        }
    del all_nist  # free the big object array
    print(f"  Loaded {len(nist_peaks):,} spectra ({time.time()-t0:.0f}s)")
    sys.stdout.flush()

    # ── Step 5: Compute similarities ──
    print(f"\n[5/5] Computing entropy + cosine for {len(candidate_pairs):,} pairs ...")
    sys.stdout.flush()
    t0 = time.time()

    # Pre-convert GNPS peaks to arrays (cached)
    gnps_arrays: Dict[int, np.ndarray] = {}
    # Best match per GNPS compound: {gnps_idx: best_result}
    best: Dict[int, dict] = {}

    for pi, (gi, nid) in enumerate(candidate_pairs):
        if (pi+1) % 20000 == 0 or pi < 5:
            elapsed = time.time() - t0
            rate = (pi+1)/elapsed if elapsed > 0 else 0
            print(f"  [{pi+1:7d}/{len(candidate_pairs)}] {rate:.0f} pairs/s  |  "
                  f"best_matches={len(best)}")
            sys.stdout.flush()

        # GNPS spectrum
        if gi not in gnps_arrays:
            gnps_arrays[gi] = spectrum_to_array(gnps_all[gi]["peaks"])
        spec_a = gnps_arrays[gi]

        # NIST spectrum (lightweight: just peaks)
        mz_b, int_b_raw = nist_peaks.get(nid, (np.array([], dtype=np.float32), np.array([], dtype=np.float32)))
        if len(mz_b) < 2:
            continue
        spec_b = np.column_stack([mz_b, int_b_raw]).astype(np.float32)

        if spec_a.shape[0] < 2 or spec_b.shape[0] < 2:
            continue

        ent = compute_entropy_sim(spec_a, spec_b)
        cos = compute_cosine_sim(spec_a, spec_b)

        # Keep best by entropy
        if gi not in best or ent > best[gi]["entropy_similarity"]:
            best[gi] = {
                "gnps_idx": gi, "nist_idx": nid,
                "entropy_similarity": round(float(ent), 6),
                "cosine_similarity": round(float(cos), 6),
            }

    print(f"\n  Done ({time.time()-t0:.0f}s)  |  {len(best):,} unique GNPS compounds matched")
    sys.stdout.flush()

    # ── Save results ──
    print(f"\n[Save] Building and writing results ...")
    sys.stdout.flush()

    # Build raw results (one per GNPS spectrum)
    raw_results = []
    for gi, br in sorted(best.items()):
        gnps = gnps_all[gi]; nid = br["nist_idx"]; ni = nist_info.get(nid, {})
        raw_results.append({
            "compound_name": gnps["compound_name"],
            "gnps_inchikey": gnps["inchikey"],
            "gnps_ionmode": gnps.get("ionmode", ""),
            "gnps_adduct": gnps.get("adduct", ""),
            "gnps_parent_mass": gnps.get("parent_mass"),
            "gnps_precursor_mz": gnps.get("precursor_mz"),
            "gnps_peaks": gnps["peaks"],
            "nist_idx": nid,
            "nist_compound_name": ni.get("compound_name", ""),
            "nist_inchikey": ni.get("inchikey", ""),
            "nist_ionmode": ni.get("ionmode", ""),
            "nist_adduct": ni.get("adduct", ""),
            "nist_parent_mass": ni.get("parent_mass"),
            "nist_precursor_mz": ni.get("precursor_mz"),
            "nist_formula": ni.get("formula", ""),
            "nist_smiles": ni.get("smiles", ""),
            "nist_spectrum_id": ni.get("spectrum_id", ""),
            "entropy_similarity": br["entropy_similarity"],
            "cosine_similarity": br["cosine_similarity"],
        })

    # Deduplicate: for same (gnps_inchikey, nist_inchikey, nist_ionmode, nist_adduct),
    # keep only the highest entropy_similarity
    dedup: Dict[Tuple[str, str, str, str], dict] = {}
    n_dup = 0
    for r in raw_results:
        key = (r["gnps_inchikey"], r["nist_inchikey"],
               r["nist_ionmode"].strip().lower(), r["nist_adduct"].strip().lower())
        if key not in dedup or r["entropy_similarity"] > dedup[key]["entropy_similarity"]:
            if key in dedup:
                n_dup += 1
            dedup[key] = r
    results = list(dedup.values())
    if n_dup > 0:
        print(f"  Deduplicated: {n_dup} redundant entries removed, {len(results):,} unique pairs remain")
    sys.stdout.flush()

    # CSV
    csv_cols = ["compound_name","gnps_inchikey","gnps_ionmode","gnps_adduct",
                "gnps_parent_mass","gnps_precursor_mz",
                "nist_compound_name","nist_inchikey","nist_ionmode","nist_adduct",
                "nist_parent_mass","nist_precursor_mz",
                "nist_formula","nist_spectrum_id",
                "entropy_similarity","cosine_similarity"]
    with open(RESULTS_CSV, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=csv_cols, extrasaction="ignore"); w.writeheader(); w.writerows(results)
    print(f"  CSV:  {RESULTS_CSV}  ({len(results):,} rows)")

    # JSON (with peaks)
    jr = []
    for r in results:
        j = {k:v for k,v in r.items() if k != "gnps_peaks"}
        j["gnps_peaks"] = [[float(p[0]),float(p[1])] for p in r["gnps_peaks"]]
        nid = r["nist_idx"]
        mz_b, int_b = nist_peaks.get(nid, (np.array([], dtype=np.float32), np.array([], dtype=np.float32)))
        j["nist_peaks"] = [[float(m),float(i)] for m,i in zip(mz_b, int_b)]
        jr.append(j)
    with open(RESULTS_JSON, "w", encoding="utf-8") as f:
        json.dump(jr, f, indent=2)
    print(f"  JSON: {RESULTS_JSON}")

    # Pickle
    with open(SPECTRA_PKL, "wb") as f:
        pickle.dump({"results": results}, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"  PKL:  {SPECTRA_PKL}")

    # ── Summary ──
    print(f"\n{'='*70}")
    print("Complete!")
    print(f"  GNPS total:     {len(gnps_all):,}")
    print(f"  IK overlap:     {n_ik_ok:,}")
    print(f"  IK + PM match:  {n_pm_ok:,}")
    print(f"  Final matches:  {len(results):,}")
    if results:
        ents = [r["entropy_similarity"] for r in results]
        coss = [r["cosine_similarity"] for r in results]
        print(f"  Entropy sim:  mean={np.mean(ents):.4f}  med={np.median(ents):.4f}  "
              f"min={np.min(ents):.4f}  max={np.max(ents):.4f}")
        print(f"  Cosine sim:   mean={np.mean(coss):.4f}  med={np.median(coss):.4f}  "
              f"min={np.min(coss):.4f}  max={np.max(coss):.4f}")
    print(f"{'='*70}")
    sys.stdout.flush()


if __name__ == "__main__":
    main()
