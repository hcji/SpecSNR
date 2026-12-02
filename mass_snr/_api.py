#!/usr/bin/env python3
"""
MassSNR — Spectral Similarity with Structural Specificity Confidence (S³NR)
===========================================================================

Single-function API for searching an unknown query spectrum against
a reference library via ms_entropy or the distance/ package, then
computing a calibrated confidence score (S³NR) for the top-1 hit and,
optionally, a permutation p-value.

Quick Start
-----------
>>> import numpy as np
>>> from mass_snr import calculate_similarity_with_snr
>>>
>>> query = np.array([[150.0, 100.0], [200.0, 50.0]], dtype=np.float32)
>>> library = [
...     {"id": "A", "precursor_mz": 150.0,
...      "peaks": np.array([[150.0, 95.0], [200.0, 48.0]], dtype=np.float32)},
...     {"id": "B", "precursor_mz": 300.0,
...      "peaks": np.array([[300.0, 80.0], [350.0, 30.0]], dtype=np.float32)},
... ]
>>> result = calculate_similarity_with_snr(query, library)
>>> print(f"Best: {result['top_id']}, SNR={result['snr']:.2f}, "
...       f"conf={result['confidence_level']}")
"""

from __future__ import annotations

import numpy as np

from ._core import estimate_pvalue_top1_removed, weighted_sem_snr as _compute_snr

# ---------------------------------------------------------------------
# Spectral similarity module (from sibling distance/ package)
# ---------------------------------------------------------------------
try:
    from distance.spectral_similarity import methods_name as _SPECTRAL_METHODS
    from distance.spectral_similarity import similarity as _spectral_similarity
    _HAS_SPECTRAL_DISTANCE = True
except ImportError:
    _SPECTRAL_METHODS = {}
    _HAS_SPECTRAL_DISTANCE = False


# =====================================================================
# Scoring function registry
# =====================================================================
def _resolve_scoring(scoring_mode: str | callable):
    """Resolve scoring function from name or callable.

    Supported names:
    - "entropy"            → ms_entropy.calculate_entropy_similarity
    - "unweighted_entropy" → ms_entropy.calculate_unweighted_entropy_similarity
    - Any method name from distance/ package (e.g. "cosine", "euclidean",
      "dot_product", "manhattan", ...) → dispatched via distance.spectral_similarity

    Returns:
        (score_func, is_spectral_method)
        is_spectral_method = True  → use distance/ package's similarity()
        is_spectral_method = False → use ms_entropy's native functions
    """
    if callable(scoring_mode):
        return scoring_mode, False

    if scoring_mode == "entropy":
        try:
            import ms_entropy as _me
        except ImportError:
            raise ImportError(
                "ms_entropy is required for scoring_mode='entropy'. "
                "Install: pip install ms_entropy"
            )
        return _me.calculate_entropy_similarity, False

    if scoring_mode == "unweighted_entropy":
        try:
            import ms_entropy as _me
        except ImportError:
            raise ImportError(
                "ms_entropy is required for scoring_mode='unweighted_entropy'. "
                "Install: pip install ms_entropy"
            )
        return _me.calculate_unweighted_entropy_similarity, False

    # Check if it's a method from the distance/ package
    if scoring_mode in _SPECTRAL_METHODS:
        if not _HAS_SPECTRAL_DISTANCE:
            raise ImportError(
                "The distance/ package is required for spectral scoring modes. "
                "Ensure the MassSNR/distance/ directory is on the Python path."
            )
        return scoring_mode, True  # is_spectral: use distance/ package

    raise ValueError(
        f"Unknown scoring_mode '{scoring_mode}'. "
        f"Use 'entropy', 'unweighted_entropy', one of the ~50 spectral methods "
        f"({sorted(_SPECTRAL_METHODS.keys())}), or pass a callable with signature "
        f"(peaks_a, peaks_b, ms2_tolerance_in_da, clean_spectra, **kwargs) -> float."
    )


# =====================================================================
# Pairwise similarity using distance/ package
# =====================================================================
def _compute_pairwise_similarities(
    query_peaks: np.ndarray,
    library_spectra: list,
    method: str,
    ms2_tolerance_in_da: float,
    clean_spectra: bool,
) -> np.ndarray:
    """Compute pairwise similarities between query and each library entry
    using the distance/ package's similarity() function.

    Args:
        query_peaks: (n_peaks, 2) float32 [m/z, intensity].
        library_spectra: List of library entries (dict with 'peaks' or raw ndarray).
        method: Distance method name (e.g. "cosine", "euclidean", "dot_product").
        ms2_tolerance_in_da: MS2 mass tolerance in Daltons.
        clean_spectra: Whether to pre-clean spectra before matching.

    Returns:
        np.ndarray of similarity scores in [0, 1], one per library entry.
    """
    n_lib = len(library_spectra)
    scores = np.zeros(n_lib, dtype=np.float64)

    for i, entry in enumerate(library_spectra):
        # Extract peaks from library entry
        if isinstance(entry, dict):
            lib_peaks = entry.get("peaks")
            if lib_peaks is None:
                scores[i] = 0.0
                continue
            lib_peaks = np.asarray(lib_peaks, dtype=np.float32)
        else:
            lib_peaks = np.asarray(entry, dtype=np.float32)

        if lib_peaks.ndim != 2 or lib_peaks.shape[1] < 2 or len(lib_peaks) == 0:
            scores[i] = 0.0
            continue

        try:
            sim = _spectral_similarity(
                spectrum_query=query_peaks,
                spectrum_library=lib_peaks,
                method=method,
                ms2_da=ms2_tolerance_in_da,
                need_clean_spectra=clean_spectra,
                need_normalize_result=True,
            )
            scores[i] = float(sim)
        except Exception:
            # If similarity computation fails, treat as dissimilar
            scores[i] = 0.0

    return scores


# =====================================================================
# Distance estimation (fingerprint only)
# =====================================================================
def _estimate_distances(
    all_scores: np.ndarray,
    top_index: int,
    library_spectra: list,
    fp_type: str = "morgan",
    fp_radius: int = 2,
    fp_nbits: int = 2048,
) -> tuple[np.ndarray, str | None]:
    """Estimate chemical distances for background weighting.

    Only uses fingerprint-based estimation (Tanimoto distance via RDKit),
    falling back to d = 1 - similarity when SMILES are unavailable.

    Returns:
        (distances, warning)
    """
    warning: str | None = None

    # Try fingerprint mode if all library entries have "smiles" keys
    has_smiles = all(
        isinstance(e, dict) and "smiles" in e for e in library_spectra
    )

    if has_smiles:
        top_entry = library_spectra[top_index]
        reference_smiles = top_entry["smiles"]
        lib_smiles = [
            e.get("smiles", "") if isinstance(e, dict) else ""
            for e in library_spectra
        ]
        try:
            from ._fingerprint import compute_distance_vector
        except ImportError:
            # RDKit not available, fall through to 1 - similarity
            has_smiles = False
        else:
            distances = compute_distance_vector(
                reference_smiles, lib_smiles,
                fp_type=fp_type, radius=fp_radius, n_bits=fp_nbits,
            )
            return distances, None

    # Fallback: d = 1 - similarity
    distances = np.clip(1.0 - all_scores, 0.0, 1.0)
    warning = (
        "Distances estimated as d = 1 - similarity. "
        "Provide SMILES in library entries for true fingerprint-based "
        "chemical distances (Tanimoto)."
    )
    return distances, warning


# =====================================================================
# Fingerprints for the permutation p-value
# =====================================================================
def _library_fingerprints(library_spectra, fp_type="morgan", fp_radius=2,
                          fp_nbits=2048):
    """Compute fingerprints for every library entry.

    Returns ``(fingerprints, reason)``.  ``fingerprints`` is a list of
    ``np.uint8`` arrays / ``None`` (invalid or missing SMILES), or ``None``
    when p-value estimation is not possible; ``reason`` explains why.
    """
    if not library_spectra or not all(isinstance(e, dict) for e in library_spectra):
        return None, ("p-value estimation requires dict library entries "
                      "with 'smiles'")
    if not all("smiles" in e for e in library_spectra):
        return None, ("p-value estimation requires a 'smiles' key in every "
                      "library entry")
    try:
        from ._fingerprint import _rdkit, smiles_to_fp
        _rdkit()
    except ImportError:
        return None, "RDKit is required for p-value estimation"

    cache: dict[str, np.ndarray | None] = {}
    fps = []
    for entry in library_spectra:
        smi = entry.get("smiles", "")
        if smi not in cache:
            try:
                cache[smi] = smiles_to_fp(smi, fp_type=fp_type,
                                          radius=fp_radius,
                                          n_bits=fp_nbits).astype(np.uint8)
            except Exception:
                cache[smi] = None
        fps.append(cache[smi])
    if all(f is None for f in fps):
        return None, "no valid SMILES for p-value estimation"
    return fps, None


def _unavailable_pvalue_fields(n_perm, reason, return_null):
    """NaN p-value fields used when the null cannot be computed."""
    out = {
        "p_value": float("nan"),
        "p_value_method": "top1_removed_shuffle",
        "p_value_n_perm": int(n_perm),
        "p_value_n_ge": 0,
        "p_value_null_mean": float("nan"),
        "p_value_null_median": float("nan"),
        "p_value_null_p95": float("nan"),
        "p_value_reason": reason or "p-value not available",
    }
    if return_null:
        out["p_value_null"] = np.empty(0, dtype=np.float64)
    return out


# =====================================================================
# Main public API
# =====================================================================
def calculate_similarity_with_snr(
    query_peaks: np.ndarray,
    library_spectra: list,
    query_precursor_mz: float = None,
    ms2_tolerance_in_da: float = 0.02,
    scoring_mode: str | callable = "entropy",
    lambda_: float = 8.0,
    variance_mode: str = "corrected",
    clean_spectra: bool = True,
    fp_type: str = "morgan",
    fp_radius: int = 2,
    fp_nbits: int = 2048,
    estimate_p_value: bool = False,
    n_permutations: int = 100,
    p_value_seed=None,
    return_p_value_null: bool = False,
    p_value_use_raw_snr: bool = True,
    **scoring_kwargs,
) -> dict:
    """Compute similarity + S³NR confidence for a query spectrum.

    Searches a query against a reference library, identifies the top-1
    match, and computes a calibrated Structural Specificity Confidence
    Score (S³NR) that answers: *how much does the best match stand out
    from the structurally weighted background?*

    S³NR measures how much the target exceeds the expected background
    relative to the expected severity of structurally implausible false
    matches.  Higher values indicate stronger structural support.

    Confidence levels:
        SNR > 5   → high confidence (confident identification)
        SNR > 2   → medium confidence
        SNR ≤ 2   → low confidence

    Input format
    ------------
    Fully compatible with ms_entropy. Library entries can be:

    (a) **FlashEntropySearch format** (recommended for N ≥ 10):
        Each entry is a dict with ``'precursor_mz'`` (float) and ``'peaks'``
        (ndarray of shape (n_peaks, 2) float32 [m/z, intensity]).
        Optional keys: ``'id'`` (str), ``'smiles'`` (str for fingerprint distances).

    (b) **Simple format** (for small libraries):
        Each entry is a plain ``np.ndarray`` of shape (n_peaks, 2) float32.
        Scoring uses pairwise comparison.

    Query: ``np.ndarray`` of shape (n_peaks, 2) float32 [m/z, intensity].

    Scoring modes
    -------------
    - ``scoring_mode="entropy"`` → ms_entropy.calculate_entropy_similarity (default)
    - ``scoring_mode="unweighted_entropy"`` → ms_entropy.calculate_unweighted_entropy_similarity
    - ``scoring_mode="cosine"`` → Cosine similarity (distance/ package)
    - ``scoring_mode="euclidean"`` → Euclidean similarity (1 - normalized euclidean distance)
    - ``scoring_mode="dot_product"`` → Dot product similarity
    - ``scoring_mode="manhattan"`` → Manhattan similarity
    - ``scoring_mode="..."`` → Any of ~50 methods from distance/ package
    - ``scoring_mode=my_func`` → any callable(peaks_a, peaks_b, tol, clean, **kw) → float

    Distance estimation
    -------------------
    Background distances for S³NR are always estimated via molecular
    fingerprints (Tanimoto distance) when SMILES are available in
    library entries, falling back to d = 1 - similarity otherwise.

    Args:
        query_peaks: (n_peaks, 2) float32 [m/z, intensity].
        library_spectra: List of library entries (dict or ndarray, see above).
        query_precursor_mz: Precursor m/z of the query spectrum. Required for
            FlashEntropySearch (dict-library + ms_entropy scoring) to
            correctly filter candidates.  If ``None``, falls back to
            ``max(query_peaks[:, 0])`` with a warning.
        ms2_tolerance_in_da: MS2 mass tolerance in Daltons.
        scoring_mode: "entropy", "unweighted_entropy", a distance/ package
            method name, or a callable.
        lambda_: **Deprecated.**  No longer used; kept for backward
            compatibility only.
        variance_mode: **Deprecated.**  No longer used; kept for backward
            compatibility only.
        clean_spectra: Whether to pre-clean spectra.
        fp_type: Fingerprint type ("morgan", "morgan_feat", "maccs",
            "topological", "atompair").
        fp_radius: Morgan fingerprint radius.
        fp_nbits: Morgan fingerprint bit length.
        estimate_p_value: If True, also estimate a one-sided permutation
            p-value for the top-1 S³NR with the "top-1 removed + shuffled"
            null (default False).  Requires valid SMILES for the library
            entries and RDKit.
        n_permutations: Number of structure shuffles for the null
            (default 100).
        p_value_seed: Optional RNG seed for reproducible p-values.
        return_p_value_null: Include the raw null SNR array in the result.
        p_value_use_raw_snr: Use the uncapped (raw) S³NR for the observed
            value and the permutation null (default True).  This avoids the
            p=1 ties produced when both real and null hit the 1000 cap.  Set
            False to reproduce the old saturated p-values.
        **scoring_kwargs: Additional kwargs passed to the scoring function
            (only used for ms_entropy-based or custom callable scoring).

    Returns:
        dict with keys:
        - top_score (float): Similarity of the best match.
        - top_index (int): Index of the best match in library_spectra.
        - top_id (str or None): Identifier of the best match.
        - top_precursor_mz (float or None): Precursor m/z of the best match.
        - snr (float): Robust Structural Specificity SNR (soft-capped at 1000).
        - snr_raw (float): Uncapped S³NR before soft saturation.
        - mu_w (float): Background mean score.
        - n_eff (float): No longer computed (always None).
        - se_w (float): Expected structural risk (noise).
        - confidence_level (str): "high" (snr > 5), "medium" (snr > 2), "low".
        - is_confident (bool): True if confidence_level == "high".
        - all_scores (np.ndarray): All similarity scores (library order).
        - n_library (int): Number of library entries.
        - distance_method (str): "fingerprint" or "1_minus_similarity".
        - distance_warning (str or None): Caveats about distance estimates.
        - estimated_distances (np.ndarray): The distance vector used.
        - p_value (float): One-sided permutation p-value (only when
          ``estimate_p_value=True``); NaN if it cannot be estimated.
        - p_value_method (str): "top1_removed_shuffle".
        - p_value_n_perm (int): Number of shuffles.
        - p_value_n_ge (int): Number of null SNRs >= the real SNR.
        - p_value_null_mean / _median / _p95 (float): Null SNR summary.
        - p_value_null (np.ndarray): Raw null SNRs (when requested).
        - p_value_reason (str): Why p_value is NaN (when it is).

    Raises:
        ImportError: If required dependencies are not installed.
        ValueError: On invalid inputs.

    Examples
    --------
    >>> import numpy as np
    >>> from mass_snr import calculate_similarity_with_snr
    >>>
    >>> # Query spectrum
    >>> query = np.array([[150.0, 100.0], [200.0, 50.0]], dtype=np.float32)
    >>>
    >>> # Library (FlashEntropySearch format)
    >>> library = [
    ...     {"id": "aspirin", "precursor_mz": 180.0,
    ...      "peaks": np.array([[120.0, 80.0], [180.0, 60.0]], dtype=np.float32)},
    ...     {"id": "caffeine", "precursor_mz": 195.0,
    ...      "peaks": np.array([[138.0, 90.0], [195.0, 70.0]], dtype=np.float32)},
    ... ]
    >>>
    >>> # Search + SNR confidence
    >>> result = calculate_similarity_with_snr(query, library)
    >>> print(f"Best match: {result['top_id']}")
    >>> print(f"SNR: {result['snr']:.2f}")
    >>> print(f"Confidence: {result['confidence_level']}")
    """
    # ms_entropy is imported lazily: only "entropy"/"unweighted_entropy"
    # scoring and the FlashEntropySearch path need it.  Distance/ scoring
    # modes work without ms_entropy.
    n_library = len(library_spectra)
    if n_library < 2:
        raise ValueError(f"Need at least 2 library entries, got {n_library}")
    if not isinstance(query_peaks, np.ndarray):
        raise TypeError(f"query_peaks must be numpy array, got {type(query_peaks).__name__}")

    # Ensure float32
    if query_peaks.dtype != np.float32:
        query_peaks = query_peaks.astype(np.float32)

    # Resolve scoring function
    score_func, is_spectral = _resolve_scoring(scoring_mode)

    # Detect library format: FlashEntropySearch dicts, or raw peak arrays
    lib_is_dicts = all(isinstance(e, dict) for e in library_spectra)

    # ================================================================
    # Case A: FlashEntropySearch format (dicts with precursor_mz + peaks)
    #         + ms_entropy scoring ("entropy" or "unweighted_entropy")
    # ================================================================
    if lib_is_dicts and not is_spectral:
        from ms_entropy import FlashEntropySearch

        # Build a copy of the library
        lib_copy: list[dict] = []
        for entry in library_spectra:
            ec = dict(entry)
            if "precursor_mz" not in ec:
                raise ValueError("Each library dict must have 'precursor_mz'")
            if "peaks" not in ec:
                raise ValueError("Each library dict must have 'peaks'")
            if isinstance(ec["peaks"], np.ndarray):
                ec["peaks"] = ec["peaks"].astype(np.float32)
            lib_copy.append(ec)

        searcher = FlashEntropySearch(
            max_ms2_tolerance_in_da=max(ms2_tolerance_in_da, 0.05)
        )

        # Pre-clean spectra for FlashEntropySearch compatibility
        lib_clean: list[dict] = []
        for entry in lib_copy:
            ec = dict(entry)
            cleaned = searcher.clean_spectrum_for_search(
                precursor_mz=entry["precursor_mz"],
                peaks=entry["peaks"],
            )
            ec["peaks"] = cleaned
            lib_clean.append(ec)

        sorted_lib = searcher.build_index(
            all_spectra_list=lib_clean,
            clean_spectra=False,
        )

        # Resolve precursor m/z
        if query_precursor_mz is not None:
            query_pmz = float(query_precursor_mz)
        else:
            query_pmz = float(np.max(query_peaks[:, 0]))
            import warnings
            warnings.warn(
                "query_precursor_mz not provided; estimated from "
                f"max(query_peaks[:, 0]) = {query_pmz:.4f}. "
                "Provide query_precursor_mz explicitly to avoid "
                "incorrect candidate filtering.",
                stacklevel=2,
            )

        results = searcher.search(
            precursor_mz=query_pmz,
            peaks=query_peaks,
            ms2_tolerance_in_da=ms2_tolerance_in_da,
            **scoring_kwargs,
        )

        if "hybrid_search" in results:
            scores_sorted = results["hybrid_search"]
        elif "open_search" in results:
            scores_sorted = results["open_search"]
        else:
            raise RuntimeError(
                f"FlashEntropySearch returned no recognized scores. "
                f"Keys: {list(results.keys())}"
            )

        # Map sorted→original order via ID
        id_to_orig: dict[str, int] = {}
        for i, entry in enumerate(lib_copy):
            eid = entry.get("id", str(i))
            id_to_orig[eid] = i

        all_scores = np.zeros(n_library, dtype=np.float64)
        for j, se in enumerate(sorted_lib):
            seid = se.get("id", str(j))
            orig = id_to_orig.get(seid, j)
            all_scores[orig] = float(scores_sorted[j])

        top_index = int(np.argmax(all_scores))
        top_score = float(all_scores[top_index])
        top_id = lib_copy[top_index].get("id", None)
        top_pmz = float(lib_copy[top_index]["precursor_mz"])

    # ================================================================
    # Case B: FlashEntropySearch dicts + spectral scoring
    #         OR simple arrays (any scoring)
    # ================================================================
    else:
        if is_spectral:
            # Use distance/ package for pairwise similarity
            all_scores = _compute_pairwise_similarities(
                query_peaks=query_peaks,
                library_spectra=library_spectra,
                method=scoring_mode,
                ms2_tolerance_in_da=ms2_tolerance_in_da,
                clean_spectra=clean_spectra,
            )
        else:
            # Pairwise ms_entropy or custom callable scoring (simple arrays)
            lib_arrays: list[np.ndarray] = []
            for e in library_spectra:
                arr = np.asarray(e, dtype=np.float32)
                if arr.ndim != 2 or arr.shape[1] != 2:
                    raise ValueError("Each library entry must be (n_peaks, 2)")
                lib_arrays.append(arr)

            all_scores = np.zeros(n_library, dtype=np.float64)
            for i, lib_peaks in enumerate(lib_arrays):
                sim = score_func(
                    query_peaks, lib_peaks,
                    ms2_tolerance_in_da=ms2_tolerance_in_da,
                    clean_spectra=clean_spectra,
                    **scoring_kwargs,
                )
                all_scores[i] = float(sim)

        top_index = int(np.argmax(all_scores))
        top_score = float(all_scores[top_index])

        if lib_is_dicts:
            top_entry = library_spectra[top_index]
            top_id = top_entry.get("id", None)
            top_pmz = float(top_entry.get("precursor_mz", 0.0))
        else:
            top_id = None
            top_pmz = None

    # ================================================================
    # Estimate chemical distances (fingerprint only)
    # ================================================================
    distances, dist_warning = _estimate_distances(
        all_scores=all_scores,
        top_index=top_index,
        library_spectra=library_spectra,
        fp_type=fp_type,
        fp_radius=fp_radius,
        fp_nbits=fp_nbits,
    )

    # Determine which distance method was used
    has_smiles = all(
        isinstance(e, dict) and "smiles" in e for e in library_spectra
    )
    try:
        from ._fingerprint import compute_distance_vector  # noqa: F401
        _has_rdkit = True
    except ImportError:
        _has_rdkit = False

    if has_smiles and _has_rdkit:
        distance_method = "fingerprint"
    else:
        distance_method = "1_minus_similarity"

    # ================================================================
    # Compute Weighted SEM-SNR
    # ================================================================
    bg_mask = np.ones(n_library, dtype=bool)
    bg_mask[top_index] = False
    bg_scores = all_scores[bg_mask]
    bg_distances = distances[bg_mask]

    # Optional: fingerprints (original candidate order) for the
    # "top-1 removed + shuffled" permutation p-value.
    fps_all = None
    pvalue_reason = None
    if estimate_p_value:
        fps_all, pvalue_reason = _library_fingerprints(
            library_spectra, fp_type=fp_type, fp_radius=fp_radius,
            fp_nbits=fp_nbits,
        )
        if fps_all is not None and fps_all[top_index] is None:
            fps_all = None
            pvalue_reason = ("the top-1 structure is unavailable; "
                             "cannot estimate a p-value")

    pvalue_fields = {}
    try:
        snr_result = _compute_snr(
            s_target=top_score,
            background_scores=bg_scores,
            background_distances=bg_distances,
            lambda_=lambda_,
            variance_mode=variance_mode,
        )
        snr_value = snr_result["snr"]
        snr_raw_value = snr_result["snr_raw"]
        mu_w = snr_result["mu_w"]
        n_eff = snr_result["n_eff"]
        se_w = snr_result["se_w"]
    except ValueError:
        # Edge case: degenerate background (all scores identical)
        snr_value = 0.0
        snr_raw_value = 0.0
        mu_w = float(np.mean(bg_scores)) if len(bg_scores) > 0 else 0.0
        n_eff = 1.0
        se_w = float("inf")

    if estimate_p_value:
        if fps_all is not None:
            pvalue_fields = estimate_pvalue_top1_removed(
                s_target=top_score,
                background_scores=bg_scores,
                real_snr=(snr_raw_value if p_value_use_raw_snr
                          else snr_value),
                candidate_fingerprints=fps_all,
                target_index=top_index,
                n_perm=n_permutations,
                seed=p_value_seed,
                return_null=return_p_value_null,
                use_raw_snr=p_value_use_raw_snr,
            )
        else:
            pvalue_fields = _unavailable_pvalue_fields(
                n_permutations, pvalue_reason or "SNR computation failed",
                return_p_value_null,
            )

    # ================================================================
    # Confidence heuristics (S³NR robust scale)
    # ================================================================
    if snr_value > 5.0:
        confidence_level = "high"
        is_confident = True
    elif snr_value > 2.0:
        confidence_level = "medium"
        is_confident = False
    else:
        confidence_level = "low"
        is_confident = False

    result = {
        "top_score": top_score,
        "top_index": top_index,
        "top_id": top_id,
        "top_precursor_mz": top_pmz,
        "snr": snr_value,
        "snr_raw": snr_raw_value,
        "mu_w": mu_w,
        "n_eff": n_eff,
        "se_w": se_w,
        "confidence_level": confidence_level,
        "is_confident": is_confident,
        "all_scores": all_scores,
        "n_library": n_library,
        "distance_method": distance_method,
        "distance_warning": dist_warning,
        "estimated_distances": distances,
    }
    result.update(pvalue_fields)
    return result


# ---------------------------------------------------------------------
# Deprecated alias (the API supports any scoring mode, not only entropy)
# ---------------------------------------------------------------------
def calculate_entropy_similarity_with_snr(*args, **kwargs):
    """Deprecated alias of :func:`calculate_similarity_with_snr`."""
    import warnings
    warnings.warn(
        "calculate_entropy_similarity_with_snr is deprecated because entropy "
        "is only one of the supported scoring modes; use "
        "calculate_similarity_with_snr instead.",
        DeprecationWarning,
        stacklevel=2,
    )
    return calculate_similarity_with_snr(*args, **kwargs)
