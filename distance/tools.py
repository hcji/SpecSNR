"""
Spectral processing utilities: cleaning, peak matching, distance normalization.

These are the support functions required by spectral_similarity.py and ms_distance.py.
"""

import numpy as np


def clean_spectrum(spectrum: np.ndarray,
                   ms2_ppm: float = None,
                   ms2_da: float = None) -> np.ndarray:
    """Clean and normalize a mass spectrum.

    Processing steps:
    1. Remove peaks with zero or negative intensity
    2. Sort by m/z ascending
    3. Deduplicate: for peaks with the same m/z, keep the one with highest intensity
    4. Normalize intensities to sum to 1

    Args:
        spectrum: (n_peaks, 2) float array [m/z, intensity].
        ms2_ppm: MS2 tolerance in ppm (unused, kept for API compatibility).
        ms2_da: MS2 tolerance in Da (unused, kept for API compatibility).

    Returns:
        Cleaned (n_peaks, 2) float32 array [m/z, normalized_intensity].
    """
    if spectrum is None or len(spectrum) == 0:
        return np.zeros((0, 2), dtype=np.float32)

    s = np.asarray(spectrum, dtype=np.float64)

    # Remove rows with non-positive m/z or intensity
    s = s[(s[:, 0] > 0) & (s[:, 1] > 0)]

    if len(s) == 0:
        return np.zeros((0, 2), dtype=np.float32)

    # Sort by m/z
    s = s[np.argsort(s[:, 0])]

    # Deduplicate: for same m/z (within float tolerance), keep max intensity
    unique_mz = []
    unique_int = []
    for i in range(len(s)):
        if i == 0:
            unique_mz.append(s[i, 0])
            unique_int.append(s[i, 1])
        elif np.isclose(s[i, 0], unique_mz[-1], rtol=1e-10):
            # Same m/z as previous — keep max intensity
            unique_int[-1] = max(unique_int[-1], s[i, 1])
        else:
            unique_mz.append(s[i, 0])
            unique_int.append(s[i, 1])

    if len(unique_mz) == 0:
        return np.zeros((0, 2), dtype=np.float32)

    result = np.column_stack([unique_mz, unique_int])

    # Normalize intensities to sum to 1
    int_sum = np.sum(result[:, 1])
    if int_sum > 0:
        result[:, 1] /= int_sum

    return result.astype(np.float32)


def match_peaks_in_spectra(spec_a: np.ndarray,
                           spec_b: np.ndarray,
                           ms2_ppm: float = None,
                           ms2_da: float = None) -> np.ndarray:
    """Match peaks between two spectra within mass tolerance.

    For each peak in spec_a, finds the closest peak in spec_b within the
    tolerance window. Returns a combined array of matched peak pairs.

    Args:
        spec_a: (n_a, 2) float array [m/z, intensity].
        spec_b: (n_b, 2) float array [m/z, intensity].
        ms2_ppm: Mass tolerance in parts-per-million (relative).
        ms2_da: Mass tolerance in Daltons (absolute).

    Returns:
        (n_matched, 3) float32 array [mz_a, intensity_a, intensity_b].
        Empty array (0, 3) if no peaks matched.
    """
    spec_a = np.asarray(spec_a, dtype=np.float64)
    spec_b = np.asarray(spec_b, dtype=np.float64)

    if len(spec_a) == 0 or len(spec_b) == 0:
        return np.zeros((0, 3), dtype=np.float32)

    mz_a = spec_a[:, 0]
    int_a = spec_a[:, 1]
    mz_b = spec_b[:, 0]
    int_b = spec_b[:, 1]

    matched = []

    for i in range(len(spec_a)):
        mz_diff = np.abs(mz_b - mz_a[i])

        # Determine tolerance
        if ms2_da is not None:
            within_tol = mz_diff <= ms2_da
        elif ms2_ppm is not None:
            within_tol = (mz_diff / mz_a[i] * 1e6) <= ms2_ppm
        else:
            within_tol = np.zeros(len(spec_b), dtype=bool)

        if np.any(within_tol):
            # Find the closest matching peak
            best_idx = np.argmin(mz_diff)
            if within_tol[best_idx]:
                matched.append([mz_a[i], int_a[i], int_b[best_idx]])

    if len(matched) == 0:
        return np.zeros((0, 3), dtype=np.float32)

    return np.array(matched, dtype=np.float32)


def match_peaks_with_mz_info_in_spectra(spec_a: np.ndarray,
                                        spec_b: np.ndarray,
                                        ms2_ppm: float = None,
                                        ms2_da: float = None) -> np.ndarray:
    """Match peaks between two spectra, retaining m/z info from both.

    For each peak in spec_a, finds the closest peak in spec_b within the
    tolerance window. Returns matched peaks with m/z and intensity from
    both spectra.

    Args:
        spec_a: (n_a, 2) float array [m/z, intensity].
        spec_b: (n_b, 2) float array [m/z, intensity].
        ms2_ppm: Mass tolerance in parts-per-million (relative).
        ms2_da: Mass tolerance in Daltons (absolute).

    Returns:
        (n_matched, 4) float32 array [mz_a, intensity_a, mz_b, intensity_b].
        Empty array (0, 4) if no peaks matched.
    """
    spec_a = np.asarray(spec_a, dtype=np.float64)
    spec_b = np.asarray(spec_b, dtype=np.float64)

    if len(spec_a) == 0 or len(spec_b) == 0:
        return np.zeros((0, 4), dtype=np.float32)

    mz_a = spec_a[:, 0]
    int_a = spec_a[:, 1]
    mz_b = spec_b[:, 0]
    int_b = spec_b[:, 1]

    matched = []

    for i in range(len(spec_a)):
        mz_diff = np.abs(mz_b - mz_a[i])

        # Determine tolerance
        if ms2_da is not None:
            within_tol = mz_diff <= ms2_da
        elif ms2_ppm is not None:
            within_tol = (mz_diff / mz_a[i] * 1e6) <= ms2_ppm
        else:
            within_tol = np.zeros(len(spec_b), dtype=bool)

        if np.any(within_tol):
            best_idx = np.argmin(mz_diff)
            if within_tol[best_idx]:
                matched.append([mz_a[i], int_a[i], mz_b[best_idx], int_b[best_idx]])

    if len(matched) == 0:
        return np.zeros((0, 4), dtype=np.float32)

    return np.array(matched, dtype=np.float32)


def normalize_distance(dist: float, dist_range: list) -> float:
    """Normalize a distance value into the [0, 1] range.

    Uses linear scaling: (dist - min) / (max - min).

    Args:
        dist: Raw distance value.
        dist_range: [min, max] expected range of the distance metric.

    Returns:
        Normalized distance clamped to [0, 1].
    """
    lo, hi = float(dist_range[0]), float(dist_range[1])

    if np.isinf(hi) or np.isinf(lo):
        if np.isinf(dist) or np.isnan(dist):
            return 1.0

        # For ranges like [-inf, hi] where the raw "distance" is actually
        # a negated similarity (more similar → more negative), use exp()
        # to correctly map: -inf → 0 (identical), hi → 1 (different).
        if np.isinf(lo) and lo < 0:
            return float(np.exp(dist - hi))

        # For ranges like [lo, inf] where raw distance ≥ 0 (0 = identical),
        # tanh provides smooth [0, 1] normalization.
        return float(np.tanh(np.abs(dist) / 2.0))

    if hi == lo:
        return 0.0

    normalized = (dist - lo) / (hi - lo)
    return float(max(0.0, min(1.0, normalized)))
