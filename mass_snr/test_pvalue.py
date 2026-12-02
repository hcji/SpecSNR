"""Tests for the optional top-1-removed permutation p-value."""

import numpy as np
import pytest

from mass_snr import estimate_pvalue_top1_removed, weighted_sem_snr
from mass_snr._core import _structural_distance_matrix


def _case(n=6, seed=7, missing=None):
    rng = np.random.default_rng(seed)
    fps = [rng.integers(0, 2, 2048).astype(np.uint8) for _ in range(n)]
    if missing is not None:
        fps[missing] = None
    scores = np.round(np.linspace(0.9, 0.1, n), 2)
    return fps, scores


def test_default_does_not_add_pvalue():
    fps, scores = _case()
    D, _ = _structural_distance_matrix(fps, scores, np.ones(len(scores), bool))
    r = weighted_sem_snr(scores[0], scores[1:], D[0, 1:])
    assert "p_value" not in r
    assert np.isfinite(r["snr"])


def test_target_index_matches_target_first():
    fps, scores = _case(missing=4)
    k = 3
    bg = np.delete(scores, k)
    fps_first = [fps[k]] + [fps[i] for i in range(len(fps)) if i != k]
    a = estimate_pvalue_top1_removed(scores[k], bg, 2.0,
                                     candidate_fingerprints=fps,
                                     target_index=k,
                                     n_perm=50, seed=42, return_null=True)
    b = estimate_pvalue_top1_removed(scores[k], bg, 2.0,
                                     candidate_fingerprints=fps_first,
                                     n_perm=50, seed=42, return_null=True)
    assert a["p_value"] == pytest.approx(b["p_value"])
    assert np.allclose(a["p_value_null"], b["p_value_null"])
    assert 1.0 / 51 - 1e-12 <= a["p_value"] <= 1.0
    assert a["p_value_method"] == "top1_removed_shuffle"


def test_reproducible_seed():
    fps, scores = _case()
    a = estimate_pvalue_top1_removed(scores[0], scores[1:], 2.0,
                                     candidate_fingerprints=fps,
                                     n_perm=30, seed=11)
    b = estimate_pvalue_top1_removed(scores[0], scores[1:], 2.0,
                                     candidate_fingerprints=fps,
                                     n_perm=30, seed=11)
    assert a["p_value"] == b["p_value"]


def test_pairwise_distance_route_matches_fingerprints():
    fps, scores = _case(missing=1)
    D, valid = _structural_distance_matrix(fps, scores, np.ones(len(scores), bool))
    a = estimate_pvalue_top1_removed(scores[0], scores[1:], 2.0,
                                     candidate_fingerprints=fps,
                                     n_perm=40, seed=5)
    b = estimate_pvalue_top1_removed(scores[0], scores[1:], 2.0,
                                     pairwise_distances=D, valid_mask=valid,
                                     n_perm=40, seed=5)
    assert a["p_value"] == pytest.approx(b["p_value"])


def test_nan_when_fewer_than_two_backgrounds():
    fps, scores = _case(n=2)
    r = estimate_pvalue_top1_removed(scores[0], np.array([scores[1]]), 2.0,
                                     candidate_fingerprints=fps)
    assert np.isnan(r["p_value"])
    assert "fewer than 2" in r["p_value_reason"]


def test_missing_fingerprints_raises():
    with pytest.raises(ValueError):
        estimate_pvalue_top1_removed(0.9, np.array([0.5, 0.4, 0.3]), 2.0)


def test_default_n_perm_is_100():
    fps, scores = _case()
    r = estimate_pvalue_top1_removed(scores[0], scores[1:], 2.0,
                                     candidate_fingerprints=fps, seed=1,
                                     return_null=True)
    assert r["p_value_n_perm"] == 100
    assert len(r["p_value_null"]) == 100


def test_raw_snr_is_default_and_saturation_can_be_restored():
    fps, scores = _case(n=8)
    raw = estimate_pvalue_top1_removed(
        scores[0], scores[1:], 2.0, candidate_fingerprints=fps,
        n_perm=20, seed=3, return_null=True)
    sat = estimate_pvalue_top1_removed(
        scores[0], scores[1:], 2.0, candidate_fingerprints=fps,
        n_perm=20, seed=3, use_raw_snr=False, return_null=True)
    assert raw["p_value_snr_mode"] == "raw"
    assert sat["p_value_snr_mode"] == "saturated"
    # Raw mode recomputes the observed SNR; saturated mode trusts the input.
    assert not np.isclose(raw["p_value_real_snr"], 2.0)
    assert sat["p_value_real_snr"] == pytest.approx(2.0)
    assert np.isfinite(raw["p_value"])
    assert np.all(np.isfinite(raw["p_value_null"]))


def test_snr_max_none_returns_raw_snr():
    fps, scores = _case()
    D, _ = _structural_distance_matrix(fps, scores, np.ones(len(scores), bool))
    r = weighted_sem_snr(scores[0], scores[1:], D[0, 1:], snr_max=None)
    assert r["snr"] == r["snr_raw"]
    assert r["snr_max"] is None


# ---------------------------------------------------------------------
# Main public API: calculate_similarity_with_snr
# ---------------------------------------------------------------------
def _api_library(n=6, seed=3):
    rng = np.random.default_rng(seed)
    smiles = ["C", "CC", "CCC", "CCCC", "CC(C)C", "c1ccccc1"]
    lib = []
    for i in range(n):
        peaks = np.column_stack([
            np.sort(rng.uniform(60, 400, 10)),
            rng.uniform(5, 100, 10),
        ]).astype(np.float32)
        lib.append({"id": "L%d" % i, "precursor_mz": float(peaks[-1, 0]),
                    "smiles": smiles[i % len(smiles)], "peaks": peaks})
    return lib


def test_api_pvalue_with_distance_scoring():
    from mass_snr import calculate_similarity_with_snr

    lib = _api_library()
    query = lib[0]["peaks"].copy()
    r = calculate_similarity_with_snr(
        query, lib, scoring_mode="cosine", estimate_p_value=True,
        n_permutations=20, p_value_seed=1, return_p_value_null=True,
    )
    assert r["p_value_n_perm"] == 20
    assert len(r["p_value_null"]) == 20
    assert 0.0 <= r["p_value"] <= 1.0
    assert r["p_value_method"] == "top1_removed_shuffle"
    assert np.isfinite(r["snr"])


def test_api_without_pvalue_has_no_pvalue_key():
    from mass_snr import calculate_similarity_with_snr

    lib = _api_library()
    r = calculate_similarity_with_snr(lib[0]["peaks"].copy(), lib,
                                      scoring_mode="cosine")
    assert "p_value" not in r


def test_api_deprecated_alias():
    from mass_snr import calculate_entropy_similarity_with_snr

    lib = _api_library()
    with pytest.warns(DeprecationWarning):
        r = calculate_entropy_similarity_with_snr(
            lib[0]["peaks"].copy(), lib, scoring_mode="cosine")
    assert np.isfinite(r["snr"])
