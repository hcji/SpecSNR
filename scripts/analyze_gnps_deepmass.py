#!/usr/bin/env python3
"""
GNPS DeepMass Annotation → SNR → Logistic Regression → Pseudo-label Pipeline
==============================================================================
1. Parse GNPS-SUSPECTLIST_converted.mgf for metadata
2. Read DeepMass annotation CSV results (one per compound)
3. Compute SpecSNR for top-1 candidate vs background
4. Compute structural similarity between top-1 SMILES and SUSPECT_NEIGHBOR
5. Train logistic regression on CASMI DeepMass data (Score + SNR → correctness)
6. Apply LR model to GNPS data → predict positive/negative + confidence score
7. Save positive predictions as GNPS-pseudo.mgf

Usage:
    python analyze_gnps_deepmass.py                  # full run
    python analyze_gnps_deepmass.py --max 100        # test with first 100 compounds
    python analyze_gnps_deepmass.py --skip-fingerprints  # use cached fingerprints

Output:
  - analysis/GNPS_deepmass/GNPS_deepmass_results.csv   (full results table)
  - analysis/GNPS_deepmass/GNPS_deepmass_positive.csv  (positive subset)
  - analysis/GNPS_deepmass/GNPS-pseudo.mgf             (positive entries as MGF)
  - analysis/GNPS_deepmass/lr_model.pkl                (trained LR model)
  - analysis/GNPS_deepmass/fingerprint_cache.pkl       (cached fingerprints)
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
import time
import json
import pickle
from collections import defaultdict
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

# ── Ensure SpecSNR packages are importable ──
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)

from mass_snr._core import weighted_sem_snr as _compute_snr
from mass_snr._fingerprint import smiles_to_fp, tanimoto_similarity

# ── Paths ──
DATA_DIR       = os.path.join(BASE_DIR, "data", "GNPS")
MGF_PATH       = os.path.join(DATA_DIR, "GNPS-SUSPECTLIST_converted.mgf")
DEEPMASS_DIR   = os.path.join(DATA_DIR, "deepmass_results")
# v1: 训练数据用 v1 生成的 CASMI benchmark (analysis/CASMI_InSilicon/casmi_tool_benchmark.csv)
CASMI_CSV      = os.path.join(BASE_DIR, "analysis", "CASMI_InSilicon", "casmi_tool_benchmark.csv")
OUTPUT_DIR     = os.path.join(BASE_DIR, "analysis", "GNPS_deepmass")
os.makedirs(OUTPUT_DIR, exist_ok=True)

RESULTS_CSV    = os.path.join(OUTPUT_DIR, "GNPS_deepmass_results.csv")
POSITIVE_CSV   = os.path.join(OUTPUT_DIR, "GNPS_deepmass_positive.csv")
MGF_OUTPUT     = os.path.join(OUTPUT_DIR, "GNPS-pseudo.mgf")
MODEL_PKL      = os.path.join(OUTPUT_DIR, "lr_model.pkl")
SCALER_PKL     = os.path.join(OUTPUT_DIR, "lr_scaler.pkl")
FP_CACHE_PKL   = os.path.join(OUTPUT_DIR, "fingerprint_cache.pkl")

# ── SNR parameters (matching benchmark_insilicon_methods.py) ──
SNR_GAMMA = 2.0
SNR_ALPHA = 10.0
SNR_MAX   = 1000.0

# ── Fingerprint settings ──
FP_TYPE  = "morgan"
FP_RADIUS = 2
FP_BITS   = 2048

RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)

# =============================================================================
# 1. MGF Parser — extract all metadata + peaks
# =============================================================================

def parse_mgf_full(filepath: str) -> Dict[str, dict]:
    """Parse GNPS MGF, returning dict keyed by compound_name with all metadata and peaks."""
    spectra: Dict[str, dict] = {}
    current_name: Optional[str] = None
    current_data: dict = {}
    current_peaks: List[Tuple[float, float]] = []
    current_raw_lines: List[str] = []  # preserve original MGF lines

    with open(filepath, "r", encoding="utf-8") as f:
        for line in f:
            line_s = line.strip()

            if line_s.startswith("BEGIN IONS"):
                current_name = None
                current_data = {}
                current_peaks = []
                current_raw_lines = [line]

            elif line_s.startswith("COMPOUND_NAME="):
                current_name = line_s.split("=", 1)[1]
                current_raw_lines.append(line)

            # 注: 元数据字段不能以 current_name 为守卫 —— 转换后的 MGF 中
            # CHARGE/PRECURSOR_MZ 写在 COMPOUND_NAME 之前，守卫会导致这两
            # 个字段对所有谱全部丢失（输出伪库缺失前体 m/z 与电荷）。
            # BEGIN IONS 处 current_data 已重置，END IONS 处要求 name 存在才保存，
            # 因此此处无条件收集是安全的。
            elif line_s.startswith("CHARGE="):
                current_data["charge"] = line_s.split("=", 1)[1]
                current_raw_lines.append(line)
            elif line_s.startswith("PRECURSOR_MZ="):
                current_data["precursor_mz"] = line_s.split("=", 1)[1]
                current_raw_lines.append(line)
            elif line_s.startswith("CHALLENGE="):
                current_data["challenge"] = line_s.split("=", 1)[1]
                current_raw_lines.append(line)
            elif line_s.startswith("ADDUCT="):
                current_data["adduct"] = line_s.split("=", 1)[1]
                current_raw_lines.append(line)
            elif line_s.startswith("IONMODE="):
                current_data["ionmode"] = line_s.split("=", 1)[1]
                current_raw_lines.append(line)
            elif line_s.startswith("PARENT_MASS="):
                current_data["parent_mass"] = line_s.split("=", 1)[1]
                current_raw_lines.append(line)
            elif line_s.startswith("FORMULA="):
                current_data["formula"] = line_s.split("=", 1)[1]
                current_raw_lines.append(line)
            elif line_s.startswith("SUSPECT_NEIGHBOR="):
                current_data["suspect_neighbor"] = line_s.split("=", 1)[1]
                current_raw_lines.append(line)

            elif line_s.startswith("END IONS") and current_name:
                current_data["peaks"] = current_peaks
                current_data["raw_lines"] = current_raw_lines + [line]
                spectra[current_name] = current_data
                current_name = None
                current_data = {}
                current_peaks = []
                current_raw_lines = []

            elif current_name and line_s and not line_s.startswith("END IONS"):
                # Peak line: m/z intensity
                current_raw_lines.append(line)
                parts = line_s.split()
                if len(parts) >= 2:
                    try:
                        current_peaks.append((float(parts[0]), float(parts[1])))
                    except ValueError:
                        pass

    print(f"  Parsed {len(spectra)} spectra from MGF.")
    return spectra


# =============================================================================
# 2. DeepMass CSV Parser
# =============================================================================

def parse_deepmass_csv(filepath: str) -> List[dict]:
    """Parse a single DeepMass annotation CSV, returning list of candidate dicts.
    
    Returns empty list if CSV is empty or has no data rows.
    """
    candidates = []
    if not os.path.exists(filepath):
        return candidates
    
    with open(filepath, "r", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader, None)
        if header is None:
            return candidates
        
        # Column indices (matching run_deepmass_annotation.py EMPTY_COLUMNS):
        # Title, MolecularFormula, CanonicalSMILES, InChIKey, Database IDs,
        # Formula Score, Structure Score, Consensus Score
        # Note: the first column is an index column (0, 1, 2, ...)
        for row in reader:
            if len(row) < 8:
                continue
            # row[0] = index, row[1] = Title, row[2] = MolecularFormula,
            # row[3] = CanonicalSMILES, row[4] = InChIKey, row[5] = Database IDs,
            # row[6] = Formula Score, row[7] = Structure Score, row[8] = Consensus Score
            smiles = row[3].strip() if len(row) > 3 else ""
            inchikey = row[4].strip() if len(row) > 4 else ""
            
            try:
                structure_score = float(row[7].strip()) if len(row) > 7 and row[7].strip() else np.nan
            except ValueError:
                structure_score = np.nan
            
            try:
                consensus_score = float(row[8].strip()) if len(row) > 8 and row[8].strip() else np.nan
            except ValueError:
                consensus_score = np.nan
            
            if smiles:  # Only keep rows with SMILES
                candidates.append({
                    "smiles": smiles,
                    "inchikey": inchikey,
                    "structure_score": structure_score,
                    "consensus_score": consensus_score,
                    "title": row[1].strip() if len(row) > 1 else "",
                    "formula": row[2].strip() if len(row) > 2 else "",
                    "database_id": row[5].strip() if len(row) > 5 else "",
                    "formula_score": float(row[6].strip()) if len(row) > 6 and row[6].strip() else np.nan,
                })
    
    return candidates


# =============================================================================
# 3. Fingerprint pre-computation
# =============================================================================

def precompute_fingerprints(all_smiles: set, cache_path: Optional[str] = None) -> Dict[str, np.ndarray]:
    """Pre-compute Morgan fingerprints for a set of SMILES strings.
    
    If cache_path is provided and exists, loads cached fingerprints from disk.
    Only computes fingerprints for new SMILES not in cache, then saves updated cache.
    """
    fp_cache: Dict[str, np.ndarray] = {}
    
    # Load existing cache if available
    if cache_path and os.path.exists(cache_path):
        print(f"  Loading cached fingerprints from: {cache_path}")
        try:
            with open(cache_path, "rb") as f:
                fp_cache = pickle.load(f)
            print(f"  Loaded {len(fp_cache):,} cached fingerprints")
        except Exception as e:
            print(f"  Warning: Failed to load cache ({e}), recomputing...")
            fp_cache = {}
    
    # Identify new SMILES
    existing = set(fp_cache.keys())
    new_smiles = [s for s in all_smiles if s and s not in existing]
    
    if not new_smiles:
        print(f"  All {len(all_smiles):,} SMILES already cached — no computation needed")
        return fp_cache
    
    print(f"  Computing fingerprints for {len(new_smiles):,} new SMILES...")
    n_ok, n_fail = 0, 0
    t0 = time.time()
    
    for i, smi in enumerate(new_smiles):
        if (i + 1) % 50000 == 0:
            elapsed = time.time() - t0
            rate = (i + 1) / elapsed if elapsed > 0 else 0
            print(f"    {i+1:,}/{len(new_smiles):,} ({rate:.0f} fps) ...")
        try:
            fp_cache[smi] = smiles_to_fp(smi, fp_type=FP_TYPE, radius=FP_RADIUS, n_bits=FP_BITS)
            n_ok += 1
        except Exception:
            n_fail += 1
    
    elapsed = time.time() - t0
    print(f"  Fingerprints: {n_ok:,} OK, {n_fail:,} failed ({elapsed:.1f}s)")
    
    # Save updated cache
    if cache_path:
        print(f"  Saving fingerprint cache ({len(fp_cache):,} entries)...")
        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        with open(cache_path, "wb") as f:
            pickle.dump(fp_cache, f, protocol=pickle.HIGHEST_PROTOCOL)
        print(f"  Saved: {cache_path}")
    
    return fp_cache


def compute_tanimoto_cached(
    fp_cache: Dict[str, np.ndarray],
    smiles_a: str,
    smiles_b: str,
) -> Optional[float]:
    """Compute Tanimoto similarity between two SMILES using cached fingerprints."""
    fp_a = fp_cache.get(smiles_a)
    fp_b = fp_cache.get(smiles_b)
    if fp_a is None or fp_b is None:
        return None
    return tanimoto_similarity(fp_a, fp_b)


# =============================================================================
# 4. SNR Computation for a single compound
# =============================================================================

def compute_snr_for_compound(
    candidates: List[dict],
    top1_idx: int,
    fp_cache: Dict[str, np.ndarray],
):
    """Compute SpecSNR for the top-1 candidate vs background candidates.
    
    Uses Tanimoto distances between the top-1 SMILES and each background SMILES.
    Falls back to score-based distance if fingerprints are unavailable.
    
    Returns (snr_float, fallback_info_dict) or (None, None) if cannot compute.
    fallback_info_dict keys: 'ref_missing' (bool), 'n_fallback' (int).
    """
    n = len(candidates)
    if n <= 1:
        return None, None
    
    top1_smiles = candidates[top1_idx]["smiles"]
    top1_score = candidates[top1_idx]["structure_score"]
    
    if np.isnan(top1_score):
        return None, None
    
    # Background masks (all except top-1)
    bg_indices = [i for i in range(n) if i != top1_idx]
    bg_scores = np.array([candidates[i]["structure_score"] for i in bg_indices], dtype=np.float64)
    bg_smiles_list = [candidates[i]["smiles"] for i in bg_indices]
    
    # Filter out NaN scores
    valid_mask = np.isfinite(bg_scores)
    if np.sum(valid_mask) == 0:
        return None, None
    
    bg_scores = bg_scores[valid_mask]
    bg_smiles_valid = [bg_smiles_list[i] for i in range(len(bg_smiles_list)) if valid_mask[i]]
    
    # Compute Tanimoto distances (1 - similarity)
    top1_fp = fp_cache.get(top1_smiles)
    bg_dists = np.zeros(len(bg_scores), dtype=np.float64)
    n_fallback = 0
    ref_missing = False
    
    if top1_fp is not None:
        for k, bg_smi in enumerate(bg_smiles_valid):
            fp_bg = fp_cache.get(bg_smi)
            if fp_bg is not None:
                sim = tanimoto_similarity(top1_fp, fp_bg)
                bg_dists[k] = 1.0 - sim
            else:
                # Fallback: use normalized score difference
                n_fallback += 1
                bg_dists[k] = 1.0 - max(0.0, min(1.0, bg_scores[k]))
    else:
        # Fallback: cannot compute reference fingerprint — use score-based distances
        ref_missing = True
        n_fallback = len(bg_scores)
        bg_dists = 1.0 - np.clip(bg_scores, 0.0, 1.0)
    
    try:
        result = _compute_snr(
            s_target=float(top1_score),
            background_scores=bg_scores,
            background_distances=bg_dists,
            gamma=SNR_GAMMA,
            alpha=SNR_ALPHA,
            snr_max=SNR_MAX,
        )
        return round(float(result["snr"]), 4), {"ref_missing": ref_missing, "n_fallback": n_fallback}
    except Exception as e:
        print(f"    SNR computation error: {e}")
        return None, None


# =============================================================================
# 5. Build results table
# =============================================================================

def build_results_table(
    spectra: Dict[str, dict],
    fp_cache: Dict[str, np.ndarray],
) -> pd.DataFrame:
    """Main loop: for each compound, read deepmass CSV, compute metrics, build table."""
    
    records = []
    total = len(spectra)
    no_csv = 0
    empty_csv = 0
    no_fingerprint = 0
    snr_computed = 0
    snr_failed = 0
    fp_fallback_total = 0       # total background candidates using score-based fallback
    fp_fallback_ref_missing = 0  # SNRs where reference fingerprint was missing
    
    print(f"\n[ Building results table for {total:,} compounds ]")
    t_start = time.time()
    
    for idx, (compound_name, meta) in enumerate(sorted(spectra.items())):
        if (idx + 1) % 5000 == 0 or idx < 5:
            elapsed = time.time() - t_start
            rate = (idx + 1) / elapsed if elapsed > 0 else 0
            print(f"  [{idx+1:6d}/{total}] {compound_name}  |  {rate:.1f} cmpds/s  |  "
                  f"empty={empty_csv} no_csv={no_csv} snr_ok={snr_computed} snr_fail={snr_failed}")
        
        csv_path = os.path.join(DEEPMASS_DIR, f"{compound_name}.csv")
        
        if not os.path.exists(csv_path):
            no_csv += 1
            continue
        
        candidates = parse_deepmass_csv(csv_path)
        
        if not candidates:
            empty_csv += 1
            continue
        
        # Top-1 candidate (first row in CSV is the best-ranked)
        top1 = candidates[0]
        
        # If top-1 has no valid structure score, skip
        if np.isnan(top1["structure_score"]):
            empty_csv += 1
            continue
        
        # Pick best by structure score (should be row 0, but verify)
        scores = np.array([c["structure_score"] for c in candidates], dtype=np.float64)
        valid = np.isfinite(scores)
        if not np.any(valid):
            empty_csv += 1
            continue
        top1_idx = int(np.argmax(scores[valid]))
        # Map back to original index
        valid_indices = np.where(valid)[0]
        top1_idx = valid_indices[top1_idx]
        top1 = candidates[top1_idx]
        
        # Compute SNR
        snr_val, fb_info = compute_snr_for_compound(candidates, top1_idx, fp_cache)
        if snr_val is not None:
            snr_computed += 1
            if fb_info:
                fp_fallback_total += fb_info["n_fallback"]
                if fb_info["ref_missing"]:
                    fp_fallback_ref_missing += 1
        else:
            snr_failed += 1
        
        # Structural similarity: top-1 SMILES vs SUSPECT_NEIGHBOR
        suspect_neighbor = meta.get("suspect_neighbor", "")
        if suspect_neighbor and top1["smiles"]:
            struct_sim = compute_tanimoto_cached(fp_cache, top1["smiles"], suspect_neighbor)
            struct_sim = round(struct_sim, 6) if struct_sim is not None else None
        else:
            struct_sim = None
        
        record = {
            "compound_identifier": compound_name,
            "inchikey": top1["inchikey"],
            "smiles": top1["smiles"],
            "deepmass_structural_score": top1["structure_score"],
            "deepmass_snr": snr_val,
            "adduct": meta.get("adduct", ""),
            "ion_mode": meta.get("ionmode", ""),
            "parent_mass": meta.get("parent_mass", ""),
            "suspect_neighbor": suspect_neighbor,
            "structural_similarity": struct_sim,
            "num_candidates": len(candidates),
            "top1_title": top1["title"],
            "top1_formula": top1["formula"],
            "top1_database_id": top1["database_id"],
            "top1_consensus_score": top1["consensus_score"],
        }
        records.append(record)
    
    elapsed = time.time() - t_start
    print(f"\n  Results: {len(records):,} compounds with DeepMass annotations")
    print(f"    No CSV file:    {no_csv:,}")
    print(f"    Empty CSV:      {empty_csv:,}")
    print(f"    SNR computed:   {snr_computed:,}")
    print(f"    SNR failed:     {snr_failed:,}")
    print(f"    Time: {elapsed:.0f}s ({elapsed/60:.1f} min)")

    if fp_fallback_total > 0:
        print(f"\n  [WARNING] RDKit fingerprint fallback used:", file=sys.stderr)
        if fp_fallback_ref_missing > 0:
            print(f"    - Reference fingerprint missing in {fp_fallback_ref_missing:,} "
                  f"SNR computations (score-based pseudo-distances used)", file=sys.stderr)
        print(f"    - {fp_fallback_total:,} background candidate(s) total used "
              f"score-based pseudo-distances", file=sys.stderr)
    
    df = pd.DataFrame(records)
    return df


# =============================================================================
# 6. Train Logistic Regression on CASMI data
# =============================================================================

def train_lr_model(casmi_csv_path: str) -> Tuple[LogisticRegression, StandardScaler, dict]:
    """Train logistic regression on CASMI DeepMass data.

    Features: deepmass_structural_score (raw), deepmass_snr (raw)
    Target: correct (rank == 1)

    v1 适配: 输入为 casmi_tool_benchmark.csv, 列名为
    DeepMass_top1_structure_score / DeepMass_snr / DeepMass_rank。

    Returns trained model, scaler, and training statistics.
    """
    print(f"\n[ Training LR model on CASMI DeepMass data ]")
    
    casmi_df = pd.read_csv(casmi_csv_path)
    
    # Filter to DeepMass data with valid scores and SNR
    mask = (
        casmi_df["DeepMass_top1_structure_score"].notna() &
        (casmi_df["DeepMass_top1_structure_score"] != "N/A") &
        casmi_df["DeepMass_snr"].notna() &
        (casmi_df["DeepMass_snr"] != "N/A") &
        casmi_df["DeepMass_rank"].notna() &
        (casmi_df["DeepMass_rank"] != "N/A")
    )
    sub = casmi_df[mask].copy()
    
    sub["DeepMass_top1_structure_score"] = sub["DeepMass_top1_structure_score"].astype(float)
    sub["DeepMass_snr"] = sub["DeepMass_snr"].astype(float)
    sub["DeepMass_rank"] = sub["DeepMass_rank"].astype(int)
    sub["correct"] = (sub["DeepMass_rank"] == 1).astype(int)
    
    X = sub[["DeepMass_top1_structure_score", "DeepMass_snr"]].values
    y = sub["correct"].values
    
    print(f"  Training samples: {len(sub):,}")
    print(f"  Correct (rank=1): {y.sum():,} ({y.mean()*100:.1f}%)")
    print(f"  Incorrect:        {(1-y).sum():,} ({(1-y.mean())*100:.1f}%)")
    
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    model = LogisticRegression(solver="lbfgs", max_iter=5000, random_state=RANDOM_SEED)
    model.fit(X_scaled, y)
    
    train_acc = model.score(X_scaled, y)
    print(f"  Training accuracy: {train_acc:.4f}")
    print(f"  Coefficients: score={model.coef_[0][0]:.4f}, snr={model.coef_[0][1]:.4f}")
    print(f"  Intercept: {model.intercept_[0]:.4f}")
    
    # Store stats for reference
    stats = {
        "n_samples": len(sub),
        "n_correct": int(y.sum()),
        "n_incorrect": int((1 - y).sum()),
        "train_accuracy": train_acc,
        "score_mean": float(X[:, 0].mean()),
        "score_std": float(X[:, 0].std()),
        "snr_mean": float(X[:, 1].mean()),
        "snr_std": float(X[:, 1].std()),
        "scaler_mean": scaler.mean_.tolist(),
        "scaler_scale": scaler.scale_.tolist(),
        "coef_score": float(model.coef_[0][0]),
        "coef_snr": float(model.coef_[0][1]),
        "intercept": float(model.intercept_[0]),
    }
    
    return model, scaler, stats


# =============================================================================
# 7. Apply LR model to GNPS results
# =============================================================================

def predict_labels(
    results_df: pd.DataFrame,
    model: LogisticRegression,
    scaler: StandardScaler,
) -> pd.DataFrame:
    """Apply trained LR model to GNPS results.
    
    Adds columns: prediction (0/1), prediction_score (probability), prediction_label (Positive/Negative)
    """
    print(f"\n[ Applying LR model to {len(results_df):,} GNPS compounds ]")
    
    df = results_df.copy()
    
    # Only predict for rows with valid score and SNR
    mask = df["deepmass_structural_score"].notna() & df["deepmass_snr"].notna()
    n_predictable = mask.sum()
    n_unpredictable = (~mask).sum()
    
    print(f"  Predictable (has score + SNR): {n_predictable:,}")
    print(f"  Unpredictable (missing data):  {n_unpredictable:,}")
    
    # Initialize columns
    df["prediction"] = None
    df["prediction_score"] = None
    df["prediction_label"] = "Unknown"
    
    if n_predictable > 0:
        X = df.loc[mask, ["deepmass_structural_score", "deepmass_snr"]].values
        X_scaled = scaler.transform(X)
        
        y_pred = model.predict(X_scaled)
        y_prob = model.predict_proba(X_scaled)[:, 1]  # Probability of class 1 (positive/correct)
        
        df.loc[mask, "prediction"] = y_pred.astype(int)
        df.loc[mask, "prediction_score"] = y_prob
        df.loc[mask, "prediction_label"] = np.where(y_pred == 1, "Positive", "Negative")
    
    n_positive = (df["prediction"] == 1).sum()
    n_negative = (df["prediction"] == 0).sum()
    print(f"  Predicted Positive: {n_positive:,}")
    print(f"  Predicted Negative: {n_negative:,}")
    print(f"  Unknown:            {n_unpredictable:,}")
    
    return df


# =============================================================================
# 8. Save positive predictions as MGF
# =============================================================================

def save_positive_mgf(
    results_df: pd.DataFrame,
    spectra: Dict[str, dict],
    output_path: str,
):
    """Save compounds with positive prediction as MGF, including all original
    MGF metadata plus additional annotation fields.
    """
    positive_df = results_df[results_df["prediction"] == 1].copy()
    
    if len(positive_df) == 0:
        print("\n[ WARNING: No positive predictions to save as MGF ]")
        return
    
    print(f"\n[ Saving {len(positive_df):,} positive predictions as MGF: {output_path} ]")
    
    with open(output_path, "w", encoding="utf-8") as f:
        n_written = 0
        for _, row in positive_df.iterrows():
            compound_name = row["compound_identifier"]
            meta = spectra.get(compound_name)
            
            if meta is None:
                continue
            
            f.write("BEGIN IONS\n")
            
            # Original metadata fields in order
            if "charge" in meta:
                f.write(f"CHARGE={meta['charge']}\n")
            if "precursor_mz" in meta:
                f.write(f"PRECURSOR_MZ={meta['precursor_mz']}\n")
            f.write(f"COMPOUND_NAME={compound_name}\n")
            if "challenge" in meta:
                f.write(f"CHALLENGE={meta['challenge']}\n")
            if "formula" in meta:
                f.write(f"FORMULA={meta['formula']}\n")
            if "adduct" in meta:
                f.write(f"ADDUCT={meta['adduct']}\n")
            if "ionmode" in meta:
                f.write(f"IONMODE={meta['ionmode']}\n")
            if "parent_mass" in meta:
                f.write(f"PARENT_MASS={meta['parent_mass']}\n")
            if "suspect_neighbor" in meta:
                f.write(f"SUSPECT_NEIGHBOR={meta['suspect_neighbor']}\n")
            
            # Additional annotation fields from DeepMass + SNR
            f.write(f"PREDICTION=Positive\n")
            f.write(f"PREDICTION_SCORE={row['prediction_score']:.6f}\n")
            
            if pd.notna(row["inchikey"]):
                f.write(f"ANNOTATION_INCHIKEY={row['inchikey']}\n")
            if pd.notna(row["smiles"]):
                f.write(f"ANNOTATION_SMILES={row['smiles']}\n")
            if pd.notna(row["deepmass_structural_score"]):
                f.write(f"ANNOTATION_STRUCTURE_SCORE={row['deepmass_structural_score']:.6f}\n")
            if pd.notna(row["deepmass_snr"]):
                f.write(f"ANNOTATION_SNR={row['deepmass_snr']:.4f}\n")
            if pd.notna(row["structural_similarity"]):
                f.write(f"ANNOTATION_SUSPECT_SIMILARITY={row['structural_similarity']:.6f}\n")
            if pd.notna(row["top1_consensus_score"]):
                f.write(f"ANNOTATION_CONSENSUS_SCORE={row['top1_consensus_score']:.6f}\n")
            
            # Peaks
            peaks = meta.get("peaks", [])
            for mz, intensity in peaks:
                f.write(f"{mz:.6f}\t{intensity:.6f}\n")
            
            f.write("END IONS\n\n")
            n_written += 1
    
    print(f"  Written: {n_written:,} spectra")


# =============================================================================
# 9. Main
# =============================================================================

def main():
    parser = argparse.ArgumentParser(description="GNPS DeepMass → SNR → LR Classification Pipeline")
    parser.add_argument("--max", type=int, default=None,
                        help="Process only first N compounds (for testing)")
    parser.add_argument("--skip-fingerprints", action="store_true",
                        help="Skip fingerprint collection/computation (use existing cache)")
    args = parser.parse_args()
    
    print("=" * 70)
    print("GNPS DeepMass → SNR → LR Classification Pipeline")
    print("=" * 70)
    sys.stdout.flush()
    
    # ── Step 1: Parse MGF ──
    print("\n[1/7] Parsing GNPS MGF file...")
    sys.stdout.flush()
    t0 = time.time()
    spectra = parse_mgf_full(MGF_PATH)
    print(f"  Parsed {len(spectra):,} spectra ({time.time() - t0:.1f}s)")
    sys.stdout.flush()
    
    # ── Step 2: Collect & compute fingerprints ──
    fp_cache: Dict[str, np.ndarray] = {}
    
    if not args.skip_fingerprints:
        print("\n[2/7] Collecting SMILES and pre-computing fingerprints...")
        sys.stdout.flush()
        t0 = time.time()
        
        all_smiles: set = set()
        
        # Add SUSPECT_NEIGHBOR SMILES from MGF
        for meta in spectra.values():
            sn = meta.get("suspect_neighbor", "")
            if sn:
                all_smiles.add(sn)
        
        # Add all candidate SMILES from DeepMass CSV results
        csv_files = sorted([f for f in os.listdir(DEEPMASS_DIR) if f.endswith(".csv")])
        print(f"  Scanning {len(csv_files):,} DeepMass CSV files for SMILES...")
        sys.stdout.flush()
        
        for i, csv_file in enumerate(csv_files):
            if (i + 1) % 10000 == 0:
                print(f"    {i+1:,}/{len(csv_files):,} ...")
                sys.stdout.flush()
            csv_path = os.path.join(DEEPMASS_DIR, csv_file)
            try:
                with open(csv_path, "r", encoding="utf-8") as f:
                    reader = csv.reader(f)
                    next(reader, None)
                    for row in reader:
                        if len(row) > 3 and row[3].strip():
                            all_smiles.add(row[3].strip())
            except Exception:
                pass
        
        print(f"  Total unique SMILES: {len(all_smiles):,}")
        sys.stdout.flush()
        fp_cache = precompute_fingerprints(all_smiles, cache_path=FP_CACHE_PKL)
        print(f"  Time: {time.time() - t0:.1f}s")
    else:
        print("\n[2/7] Loading cached fingerprints...")
        sys.stdout.flush()
        if os.path.exists(FP_CACHE_PKL):
            with open(FP_CACHE_PKL, "rb") as f:
                fp_cache = pickle.load(f)
            print(f"  Loaded {len(fp_cache):,} fingerprints")
        else:
            print(f"  ERROR: Fingerprint cache not found at {FP_CACHE_PKL}")
            print(f"  Run without --skip-fingerprints first.")
            sys.exit(1)
    sys.stdout.flush()
    
    # ── Apply --max limit to spectra ──
    if args.max is not None:
        sorted_names = sorted(spectra.keys())[:args.max]
        spectra = {k: spectra[k] for k in sorted_names}
        print(f"\n  [--max {args.max}] Limited to {len(spectra):,} compounds")
        sys.stdout.flush()
    
    # ── Step 3: Build results table ──
    print("\n[3/7] Building results table...")
    sys.stdout.flush()
    t0 = time.time()
    results_df = build_results_table(spectra, fp_cache)
    print(f"  Time: {time.time() - t0:.1f}s")
    sys.stdout.flush()
    
    # ── Step 4: Train logistic regression on CASMI data ──
    print("\n[4/7] Training logistic regression on CASMI deepmass_1 data...")
    sys.stdout.flush()
    model, scaler, lr_stats = train_lr_model(CASMI_CSV)
    
    with open(MODEL_PKL, "wb") as f:
        pickle.dump({"model": model, "scaler": scaler, "stats": lr_stats}, f)
    print(f"  Model saved: {MODEL_PKL}")
    sys.stdout.flush()
    
    # ── Step 5: Apply LR model to GNPS data ──
    print("\n[5/7] Applying LR model to GNPS data...")
    sys.stdout.flush()
    results_df = predict_labels(results_df, model, scaler)
    sys.stdout.flush()
    
    # ── Step 6: Save results table ──
    print(f"\n[6/7] Saving results tables...")
    sys.stdout.flush()
    results_df.to_csv(RESULTS_CSV, index=False)
    print(f"  Full results: {RESULTS_CSV} ({len(results_df):,} rows)")
    
    positive_df = results_df[results_df["prediction"] == 1].copy()
    positive_df.to_csv(POSITIVE_CSV, index=False)
    print(f"  Positive subset: {POSITIVE_CSV} ({len(positive_df):,} rows)")
    sys.stdout.flush()
    
    # ── Step 7: Save positive predictions as MGF ──
    print(f"\n[7/7] Saving positive predictions as MGF...")
    sys.stdout.flush()
    save_positive_mgf(results_df, spectra, MGF_OUTPUT)
    sys.stdout.flush()
    
    # ── Summary ──
    print(f"\n{'=' * 70}")
    print("Pipeline complete!")
    print(f"  Full results table:    {RESULTS_CSV}")
    print(f"  Positive subset CSV:   {POSITIVE_CSV}")
    print(f"  Positive MGF:          {MGF_OUTPUT}")
    print(f"  LR model:              {MODEL_PKL}")
    print(f"{'=' * 70}")
    
    n_total = len(results_df)
    n_positive = (results_df["prediction"] == 1).sum()
    n_negative = (results_df["prediction"] == 0).sum()
    n_unknown = (results_df["prediction_label"] == "Unknown").sum()
    
    print(f"\nSummary:")
    print(f"  Total compounds with DeepMass results: {n_total:,}")
    print(f"  Predicted Positive (reliable):         {n_positive:,}")
    print(f"  Predicted Negative (unreliable):       {n_negative:,}")
    print(f"  Unknown (insufficient data):           {n_unknown:,}")
    
    if n_positive > 0:
        pos_scores = results_df.loc[results_df["prediction"] == 1, "prediction_score"]
        print(f"  Positive confidence score range:       [{pos_scores.min():.4f}, {pos_scores.max():.4f}]")
        print(f"  Positive confidence score median:      {pos_scores.median():.4f}")
    sys.stdout.flush()


if __name__ == "__main__":
    main()
