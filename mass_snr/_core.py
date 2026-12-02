"""
Internal core: Robust Structural Specificity SNR (S³NR) computation.

S³NR quantifies how well a target match stands out against a background
of structurally characterised candidates.  The noise term represents the
**expected severity of structurally non-specific false matches**,
estimated via a Softmax-weighted expectation of structural risk.

    μ        = mean(S_background)
    Signal   = (S_target − μ) / max(1 − μ, ε)      ← normalised improvement
    Risk_i   = S_i × d_i^γ
    w_i      = softmax(α × Risk_i)                  ← focus on severe risks
    Noise    = Σ w_i × Risk_i                       ← expected risk
    S³NR     = Signal / (Noise + ε)

The resulting S³NR measures how much the target exceeds the expected
background relative to the expected severity of structurally implausible
matches.

Not intended for direct import — use mass_snr.py for the public API.
"""

from __future__ import annotations

import numpy as np


# =====================================================================
# Structural risk
# =====================================================================
def compute_structural_risk(
    scores: np.ndarray,
    distances: np.ndarray,
    gamma: float,
) -> np.ndarray:
    """Compute structural risk for each background candidate.

    R_i = S_i × d_i^γ

    Interpretation:
        A high score paired with a large chemical distance signals a
        *structurally non-specific* false match — it is chemically
        distant yet scored well, which should increase the noise floor.

        Nearby molecules (d_i ≈ 0) naturally contribute very little
        regardless of their score.

    Args:
        scores: 1D array of background similarity scores.
        distances: 1D array of structural distances in [0, 1].
        gamma: Exponent controlling distance penalty (default 2.0).

    Returns:
        1D NumPy array of structural risk values (same shape as inputs).
    """
    return scores * (distances ** gamma)


# =====================================================================
# Softmax weights
# =====================================================================
def compute_softmax_weights(
    risk: np.ndarray,
    alpha: float,
) -> np.ndarray:
    """Compute numerically stable Softmax weights over structural risk.

        x      = α × risk
        x      = x − max(x)          ← stability shift
        w_raw  = exp(x)
        w      = w_raw / sum(w_raw)

    The resulting weights sum to 1.0 and emphasise high-risk candidates
    while suppressing the influence of numerous low-risk molecules.

    Args:
        risk: 1D array of structural risk values (non-negative).
        alpha: Temperature/sharpness parameter (default 10.0).
            Higher values focus more sharply on the worst offenders.

    Returns:
        1D NumPy array of Softmax weights summing to 1.0.
    """
    x = alpha * risk
    x = x - np.max(x)  # numerical stability
    w_raw = np.exp(x)
    w_sum = float(np.sum(w_raw))
    if w_sum == 0.0:
        # All weights underflowed → uniform fallback
        n = len(risk)
        return np.full(n, 1.0 / n, dtype=np.float64)
    return w_raw / w_sum


# =====================================================================
# Structural noise (Softmax-weighted expectation)
# =====================================================================
def compute_structural_noise(
    risk: np.ndarray,
    weights: np.ndarray,
) -> float:
    """Compute structural noise as the Softmax-weighted expectation of risk.

        Noise = Σ w_i × Risk_i

    This is a robust alternative to RMS.  Softmax weighting naturally
    focuses on the most severe false matches while preventing any single
    outlier from dominating.

    Args:
        risk: 1D array of structural risk values.
        weights: 1D array of Softmax weights (summing to 1.0).

    Returns:
        Float — the expected structural risk level.
    """
    # np.sum(a * b) instead of np.dot: BLAS dot on 1-D arrays aborts the
    # interpreter in some environments (delay-load failure) once n grows.
    return float(np.sum(np.asarray(weights, dtype=np.float64)
                        * np.asarray(risk, dtype=np.float64)))


# =====================================================================
# Score normalisation
# =====================================================================
def _normalize_scores_to_01(
    s_target: float,
    background_scores: np.ndarray,
) -> tuple[float, np.ndarray]:
    """Normalize target and background scores to [0, 1] range in-place.

    Uses pure multiplicative scaling whenever possible so that pairwise
    ratios are preserved.  The three branches are:

    * already in [0, 1]          → no change
    * all ≥ 0, some > 1          → divide by max  (pure scaling)
    * all ≤ 0                    → 1 + value / |min|  (reflect + scale)
    * mixed signs                → min-max affine fallback

    This makes :func:`weighted_sem_snr` robust to arbitrary score ranges
    (e.g. negative log-probabilities, raw energy scores, …) without
    requiring the caller to pre-normalise.
    """
    all_vals = np.append(background_scores, s_target)

    s_min = float(np.min(all_vals))
    s_max = float(np.max(all_vals))

    # Already in the expected range — nothing to do.
    if s_min >= 0.0 and s_max <= 1.0:
        return s_target, background_scores

    # All non-negative: pure multiplicative scaling.
    if s_min >= 0.0 and s_max > 0.0:
        return s_target / s_max, background_scores / s_max

    # All non-positive: reflect across zero, then scale.
    if s_max <= 0.0 and s_min < 0.0:
        denom = abs(s_min)
        return 1.0 + s_target / denom, 1.0 + background_scores / denom

    # Mixed signs: affine (shift + scale) — preserves ordering and gaps.
    rng = s_max - s_min
    if rng > 0.0:
        return (s_target - s_min) / rng, (background_scores - s_min) / rng

    # Degenerate: all scores identical.
    return s_target, background_scores


# =====================================================================
# Validation helpers
# =====================================================================
def validate_inputs(
    s_target: float,
    bg_scores: np.ndarray,
    bg_dists: np.ndarray,
) -> None:
    """Raise ValueError on invalid inputs to weighted_sem_snr.

    Checks types, shapes, finiteness, and distance bounds.
    """
    if not isinstance(bg_scores, np.ndarray) or not isinstance(bg_dists, np.ndarray):
        raise TypeError("background_scores and background_distances must be numpy arrays")
    if bg_scores.size == 0:
        raise ValueError("Background scores array is empty")
    if bg_dists.size == 0:
        raise ValueError("Background distances array is empty")
    if bg_scores.ndim != 1 or bg_dists.ndim != 1:
        raise ValueError("Background arrays must be 1D")
    if len(bg_scores) != len(bg_dists):
        raise ValueError(
            f"Length mismatch: scores={len(bg_scores)}, distances={len(bg_dists)}"
        )
    if not np.isfinite(s_target):
        raise ValueError(f"s_target must be finite, got {s_target}")
    if not np.all(np.isfinite(bg_scores)):
        raise ValueError("Background scores contain non-finite values")
    if not np.all(np.isfinite(bg_dists)):
        raise ValueError("Background distances contain non-finite values")
    if np.min(bg_dists) < -1e-12 or np.max(bg_dists) > 1.0 + 1e-12:
        raise ValueError(
            f"Distances must be in [0,1], got min={np.min(bg_dists):.4f}, max={np.max(bg_dists):.4f}"
        )


# =====================================================================
# Main computation
# =====================================================================
def weighted_sem_snr(
    s_target: float,
    background_scores: np.ndarray,
    background_distances: np.ndarray,
    lambda_: float = 8.0,
    variance_mode: str = "corrected",
    eps: float = 1e-12,
    se_floor: float = 0.02,
    gamma: float = 2.0,
    alpha: float = 10.0,
    snr_max: float = 1000.0,
) -> dict:
    """Compute Robust Structural Specificity SNR (S³NR) for a single target.

    S³NR measures how much a target match exceeds the expected background
    relative to the expected severity of structurally implausible false
    matches.  The noise term is a **Softmax-weighted expectation of
    structural risk** rather than a statistical variance.

    Mathematical definition
    -----------------------
        μ        = mean(S_i)                              # background baseline
        Signal   = (S_target − μ) / max(1 − μ, ε)         # normalised improvement
        R_i      = S_i × d_i^γ                            # structural risk
        w_i      = softmax(α × R_i)                        # risk-focused weights
        Noise    = Σ w_i × R_i                             # expected risk
        SNR_raw  = Signal / (Noise + ε)
        SNR      = SNR_max × SNR_raw / (SNR_raw + SNR_max) # soft saturation

    The soft saturation maps SNR_raw ∈ [0, ∞) → SNR ∈ [0, SNR_max).
    Values well below SNR_max are barely changed; extreme values are
    smoothly capped at SNR_max (default 1000).

    **Score auto-normalisation:**  Before computing the signal, *both*
    ``s_target`` and ``background_scores`` are automatically normalised
    into [0, 1] using the scheme described in :func:`_normalize_scores_to_01`.
    This makes the function robust to arbitrary score ranges (e.g. raw
    energy values, negative log-likelihoods) — callers do **not** need to
    pre-scale their scores.

    Intuition
    ---------
    - **Acceptable ambiguity**: several structurally similar molecules
      (low d_i) score highly → low risk → noise stays small.
    - **Severe ambiguity**: chemically distant molecules (high d_i)
      also score highly → high risk → softmax weights focus on them
      → noise increases → SNR drops.
    - **Normalised signal**: dividing by ``1 − μ`` makes scores
      comparable across datasets with different background means.

    Args:
        s_target: Score of the target candidate.
        background_scores: 1D array of background scores (excluding target).
        background_distances: 1D array of structural distances [0,1] to
            each background candidate.  0 = identical structure,
            1 = maximally different structure.
        lambda_: **Deprecated.**  No longer used; kept for backward
            compatibility only.
        variance_mode: **Deprecated.**  No longer used; kept for
            backward compatibility only.
        eps: Small-value threshold to prevent division by zero.
        se_floor: **Deprecated.**  No longer used; kept for backward
            compatibility only.
        gamma: Exponent controlling the distance penalty in the
            structural risk term (default 2.0).
        alpha: Softmax sharpness parameter (default 10.0).  Higher
            values focus more sharply on the worst-offender candidates.
        snr_max: Upper saturation bound for SNR (default 1000.0).
            SNR ∈ [0, snr_max).  Values well below snr_max are
            minimally affected; extreme values approach snr_max
            asymptotically.  ``None`` disables saturation entirely and
            returns the raw (uncapped) SNR.

    Returns:
        dict with keys:
        - s_target (float): The target score.
        - mu_w (float): Background baseline (arithmetic mean of scores).
        - var_w (float): Noise squared (expected risk²).
        - std_w (float): Expected structural risk (noise).
        - se_w (float): Expected structural risk (same as std_w).
        - n_eff (None): No longer computed.
        - snr (float): Soft-saturated S³NR ∈ [0, snr_max).
        - base_snr (float): Raw SNR before saturation (kept for compat).
        - snr_raw (float): Raw SNR before saturation (same as base_snr).
        - se_regularized (float): Set to noise (kept for compatibility).
        - se_floor (float): Stored value of the deprecated parameter.
        - weights (np.ndarray): Softmax weights over background candidates.
        - weight_sum (float): Sum of softmax weights (always 1.0).
        - variance_mode (str): Always ``"softmax_structural_noise"``.
        - signal (float): Normalised improvement over background.
        - structural_noise (float): Expected structural risk.
        - risk (np.ndarray): Per-candidate structural risk values.
        - gamma (float): The gamma exponent used.
        - alpha (float): The alpha (softmax sharpness) used.

    Raises:
        TypeError: If background arrays are not NumPy arrays.
        ValueError: On empty arrays, shape mismatches, non-finite values,
            or distances outside [0, 1].
    """
    validate_inputs(s_target, background_scores, background_distances)

    # ── Step 0: normalise scores to [0, 1] so the signal denominator
    #    max(1−μ, ε) behaves correctly for arbitrary score ranges ──
    s_target, background_scores = _normalize_scores_to_01(
        s_target, background_scores,
    )

    # ── Step 1: background baseline (plain arithmetic mean) ──
    mu = float(np.mean(background_scores))

    # ── Step 2: normalised signal (non-negative) ──
    #    When s_target ≤ μ the target does not beat the background
    #    expectation → signal = 0 → SNR = 0 (no confidence).
    signal_raw = (s_target - mu) / max(1.0 - mu, eps)
    signal = max(signal_raw, 0.0)

    # ── Step 3: structural risk ──
    risk = compute_structural_risk(background_scores, background_distances, gamma)

    # ── Step 4: softmax weights ──
    weights = compute_softmax_weights(risk, alpha)

    # ── Step 5: expected structural risk (noise) ──
    noise = compute_structural_noise(risk, weights)

    # ── Step 6: robust structural specificity SNR ──
    snr_raw = signal / (noise + eps)

    # ── Step 7: soft saturation to [0, SNR_MAX) ──
    #    f(x) = SNR_MAX * x / (x + SNR_MAX)
    #    For x << SNR_MAX:  f(x) ≈ x       (minimal change)
    #    For x → ∞:         f(x) → SNR_MAX (bounded)
    #    snr_max=None keeps the raw (uncapped) value.
    if snr_max is None:
        snr = snr_raw
    else:
        snr = snr_max * snr_raw / (snr_raw + snr_max)

    return {
        # ── Backward-compatible keys ──
        "s_target": s_target,
        "mu_w": mu,
        "var_w": noise ** 2,
        "std_w": noise,
        "se_w": noise,
        "n_eff": None,
        "snr": snr,
        "base_snr": snr_raw,
        "se_regularized": noise,
        "se_floor": se_floor,
        "weights": weights,
        "weight_sum": 1.0,
        "variance_mode": "softmax_structural_noise",
        # ── S³NR fields ──
        "signal": signal,
        "structural_noise": noise,
        "snr_raw": snr_raw,
        "risk": risk,
        "gamma": gamma,
        "alpha": alpha,
        "snr_max": snr_max,
    }


# =====================================================================
# Permutation p-value: top-1 removed + shuffled structures
# =====================================================================
def _structural_distance_matrix(fingerprints, scores, valid_mask):
    """Pairwise 1 - Tanimoto distances with a score-based fallback.

    ``fingerprints`` is a sequence of length n (row 0 = real target); entries
    may be None.  Pairs involving a candidate without a structure fall back
    to ``1 - score`` of the other side, matching the convention used by the
    matching scripts.
    """
    n = len(fingerprints)
    first = next((f for f in fingerprints if f is not None), None)
    if first is None:
        raise ValueError("candidate_fingerprints contains no usable structure")
    n_bits = int(np.asarray(first).ravel().size)
    F = np.zeros((n, n_bits), dtype=np.float32)
    valid = np.zeros(n, dtype=bool)
    for i, f in enumerate(fingerprints):
        if f is not None:
            F[i] = np.asarray(f, dtype=np.float32).ravel()
            valid[i] = True
    valid &= np.asarray(valid_mask, dtype=bool)

    # einsum instead of matmul: avoids BLAS (some environments abort on
    # float32 matmul) and the matrices are small in practice.
    inter = np.einsum("ik,jk->ij", F, F, optimize=False)
    pop = F.sum(axis=1)
    union = pop[:, None] + pop[None, :] - inter
    with np.errstate(divide="ignore", invalid="ignore"):
        D = 1.0 - inter / union
    D[~np.isfinite(D)] = 1.0
    D = np.clip(D, 0.0, 1.0)

    scores = np.asarray(scores, dtype=np.float64).ravel()
    fallback = 1.0 - scores[None, :]
    bad = ~(valid[:, None] & valid[None, :])
    D[bad] = np.broadcast_to(fallback, (n, n))[bad]
    return D, valid


def _pvalue_result(p, n_perm, n_ge, null, return_null, reason=None):
    """Assemble the p-value fields returned by the estimator."""
    null = np.asarray(null, dtype=np.float64)
    out = {
        "p_value": float(p),
        "p_value_method": "top1_removed_shuffle",
        "p_value_n_perm": int(n_perm),
        "p_value_n_ge": int(n_ge),
        "p_value_null_mean": float(np.mean(null)) if null.size else float("nan"),
        "p_value_null_median": float(np.median(null)) if null.size else float("nan"),
        "p_value_null_p95": float(np.percentile(null, 95)) if null.size else float("nan"),
    }
    if return_null:
        out["p_value_null"] = null
    if reason is not None:
        out["p_value_reason"] = reason
    return out


def estimate_pvalue_top1_removed(
    s_target: float,
    background_scores: np.ndarray,
    real_snr: float,
    candidate_fingerprints=None,
    pairwise_distances=None,
    valid_mask=None,
    target_index: int = 0,
    n_perm: int = 100,
    gamma: float = 2.0,
    alpha: float = 10.0,
    snr_max: float = 1000.0,
    use_raw_snr: bool = True,
    eps: float = 1e-12,
    seed=None,
    return_null: bool = False,
) -> dict:
    """One-sided permutation p-value for a real S3NR value.

    Null model ("top-1 removed + shuffled"):
      1. remove the real top-1 candidate from the candidate set;
      2. the best remaining candidate (2nd best score) becomes the target;
      3. the structure labels of the remaining candidates are shuffled;
      4. S3NR is recomputed; repeated ``n_perm`` times.

    By default (``use_raw_snr=True``) both the observed and the null S3NR
    are computed **without** the soft saturation cap.  This avoids p = 1
    ties caused by real and null values both hitting ``snr_max`` (1000).
    Pass ``use_raw_snr=False`` for the previous saturated behaviour.

    The p-value is ``p = (1 + #{null >= real_snr}) / (n_perm + 1)``.
    ``candidate_fingerprints`` / ``pairwise_distances`` must cover the full
    candidate set in its original order; ``background_scores`` are the scores
    of all candidates except the real top-1, in that same order.
    ``target_index`` tells where the real top-1 sits (default 0).

    Args:
        s_target: Score of the real top-1 candidate.
        background_scores: 1D scores of the other candidates (original order,
            excluding the target).
        real_snr: S3NR of the real top-1 (already computed).  With
            ``use_raw_snr=True`` this value is **recomputed internally** from
            the uncapped statistic, so callers do not need to pass a raw
            value; with ``use_raw_snr=False`` it is used as given.
        candidate_fingerprints: Sequence of n binary fingerprints in original
            order; None entries denote candidates without a usable structure.
        pairwise_distances: Optional (n, n) structural distance matrix.
        valid_mask: Optional boolean mask of usable structures.
        target_index: Index of the real top-1 in the full candidate order
            (default 0).
        n_perm: Number of shuffles (default 100).
        gamma, alpha, snr_max, eps: S3NR parameters (same defaults as
            :func:`weighted_sem_snr`).  ``snr_max`` is used only when
            ``use_raw_snr=False``.
        use_raw_snr: Use uncapped S3NR for the observed value and the null
            (default True).  Set False to reproduce the old saturated test.
        seed: Optional RNG seed.
        return_null: Include the raw null SNR array in the result.

    Returns:
        dict with ``p_value``, ``p_value_method``, ``p_value_n_perm``,
        ``p_value_n_ge``, ``p_value_null_mean/median/p95``; ``p_value_null``
        when ``return_null``; ``p_value_reason`` when the p-value is NaN.
    """
    bg = np.asarray(background_scores, dtype=np.float64).ravel()
    real_snr = float(real_snr)
    if not use_raw_snr and not np.isfinite(real_snr):
        raise ValueError("real_snr must be finite")
    if bg.size < 2:
        return _pvalue_result(np.nan, n_perm, 0, np.empty(0), return_null,
                              reason="fewer than 2 remaining candidates")
    if int(n_perm) < 1:
        return _pvalue_result(np.nan, n_perm, 0, np.empty(0), return_null,
                              reason="n_perm must be >= 1")
    n = bg.size + 1
    target_index = int(target_index)
    if not (0 <= target_index < n):
        raise ValueError("target_index must be in [0, %d), got %d"
                         % (n, target_index))

    scores_all = np.insert(bg, target_index, float(s_target))
    if pairwise_distances is not None:
        D = np.asarray(pairwise_distances, dtype=np.float64)
        if D.ndim != 2 or D.shape != (n, n):
            raise ValueError("pairwise_distances must be (%d, %d), got %s"
                             % (n, n, D.shape))
        D = np.clip(np.nan_to_num(D, nan=1.0, posinf=1.0, neginf=0.0), 0.0, 1.0)
        if valid_mask is None:
            valid = np.ones(n, dtype=bool)
        else:
            valid = np.asarray(valid_mask, dtype=bool).ravel()
            if valid.size != n:
                raise ValueError("valid_mask must have length %d" % n)
    else:
        if candidate_fingerprints is None:
            raise ValueError("candidate_fingerprints or pairwise_distances "
                             "is required for p-value estimation")
        fps = list(candidate_fingerprints)
        if len(fps) != n:
            raise ValueError("candidate_fingerprints must contain %d rows "
                             "(target + backgrounds), got %d" % (n, len(fps)))
        if valid_mask is None:
            mask = np.ones(n, dtype=bool)
        else:
            mask = np.asarray(valid_mask, dtype=bool).ravel()
            if mask.size != n:
                raise ValueError("valid_mask must have length %d" % n)
        scores_all = np.insert(bg, target_index, float(s_target))
        D, valid = _structural_distance_matrix(fps, scores_all, mask)

    keep = np.array([i for i in range(n) if i != target_index], dtype=int)

    if use_raw_snr:
        # Recompute the observed S3NR without the saturation cap so that the
        # comparison is on the same scale as the raw null.  ``keep`` is in
        # ascending original order, matching ``bg``.
        real_snr = float(weighted_sem_snr(
            float(s_target), bg, D[target_index, keep],
            gamma=gamma, alpha=alpha, snr_max=None, eps=eps,
        )["snr_raw"])
        if not np.isfinite(real_snr):
            raise ValueError("recomputed raw real_snr must be finite")

    rem_scores = scores_all[keep]
    D_rem = D[np.ix_(keep, keep)]
    valid_rem = valid[keep]
    t = int(np.argmax(rem_scores))
    bg_idx = np.array([j for j in range(rem_scores.size) if j != t], dtype=int)
    valid_pos = np.flatnonzero(valid_rem)
    if valid_pos.size == 0:
        return _pvalue_result(np.nan, n_perm, 0, np.empty(0), return_null,
                              reason="no usable structures among remaining candidates")

    rng = np.random.default_rng(seed)
    null = np.empty(int(n_perm), dtype=np.float64)
    for k in range(int(n_perm)):
        lab = np.arange(bg.size)
        lab[valid_pos] = valid_pos[rng.permutation(valid_pos.size)]
        row = D_rem[lab[t], lab]
        null[k] = weighted_sem_snr(
            rem_scores[t], rem_scores[bg_idx], row[bg_idx],
            gamma=gamma, alpha=alpha,
            snr_max=(None if use_raw_snr else snr_max), eps=eps,
        )["snr"]

    n_ge = int(np.sum(null >= real_snr))
    p = (1.0 + n_ge) / (int(n_perm) + 1.0)
    out = _pvalue_result(p, n_perm, n_ge, null, return_null)
    out["p_value_snr_mode"] = "raw" if use_raw_snr else "saturated"
    out["p_value_real_snr"] = float(real_snr)
    return out
