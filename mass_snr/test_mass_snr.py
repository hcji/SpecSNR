"""Tests for mass_snr."""

import numpy as np
import pytest

from mass_snr import calculate_entropy_similarity_with_snr


# Check ms_entropy availability
try:
    import ms_entropy  # noqa: F401
    MS_OK = True
except ImportError:
    MS_OK = False

pytestmark = pytest.mark.skipif(not MS_OK, reason="ms_entropy not installed")


def _make_library(n: int = 6, with_smiles: bool = False) -> list[dict]:
    """Generate synthetic library spectra with shared peak pools,
    so cross-similarity is non-zero and SNR is computable."""
    rng = np.random.default_rng(42)
    # Shared peak pool
    pool_mz = np.sort(rng.uniform(60, 500, 80))
    pool_int = rng.uniform(5, 100, 80)

    lib = []
    for i in range(n):
        # Each spectrum draws from a sliding window of the pool
        center = int(i / n * 80)
        window = 20
        start = max(0, center - window // 2)
        end = min(80, center + window // 2)
        n_peaks = rng.integers(5, 15)
        idx = rng.choice(np.arange(start, end), size=min(n_peaks, end - start), replace=False)
        peaks = np.column_stack([pool_mz[idx], pool_int[idx] * rng.uniform(0.5, 1.5, len(idx))])
        peaks = peaks[np.argsort(peaks[:, 0])].astype(np.float32)
        # Ensure minimum m/z spacing for FlashEntropySearch
        if len(peaks) > 1:
            keep = [0]
            for k in range(1, len(peaks)):
                if peaks[k, 0] - peaks[keep[-1], 0] >= 0.15:
                    keep.append(k)
            peaks = peaks[np.array(keep)]
        entry = {
            "id": f"LIB_{i}",
            "precursor_mz": float(peaks[-1, 0]),
            "peaks": peaks,
        }
        if with_smiles:
            # Use valid SMILES: vary carbon chain length and branching
            smiles_pool = ["C", "CC", "CCC", "CCCC", "CC(C)C", "CC(C)CC",
                           "CCCC(C)C", "C1CC1", "C1CCC1", "c1ccccc1"]
            entry["smiles"] = smiles_pool[i % len(smiles_pool)]
        lib.append(entry)
    return lib


# ---- Basic functionality ----

def test_returns_expected_keys():
    lib = _make_library(5)
    query = lib[0]["peaks"].copy()
    r = calculate_entropy_similarity_with_snr(
        query, lib, query_precursor_mz=lib[0]["precursor_mz"]
    )
    expected = {"top_score", "top_index", "top_id", "snr", "mu_w",
                "n_eff", "se_w", "confidence_level", "is_confident",
                "all_scores", "n_library", "distance_method", "estimated_distances"}
    assert set(r.keys()) >= expected
    assert r["n_library"] == 5
    assert len(r["all_scores"]) == 5


def test_self_match_identified_and_has_positive_snr():
    """A self-match should be correctly identified and yield a positive SNR."""
    lib = _make_library(8)
    query = lib[3]["peaks"].copy()
    r = calculate_entropy_similarity_with_snr(
        query, lib, query_precursor_mz=lib[3]["precursor_mz"]
    )
    assert r["top_index"] == 3, f"Expected index 3, got {r['top_index']}"
    assert r["snr"] > 0.0, f"Expected positive SNR, got {r['snr']}"
    assert r["top_score"] > 0.9, f"Self-match should score highly, got {r['top_score']}"


def test_scoring_mode_unweighted_entropy():
    lib = _make_library(5)
    query = lib[0]["peaks"].copy()
    r = calculate_entropy_similarity_with_snr(
        query, lib, query_precursor_mz=lib[0]["precursor_mz"],
        scoring_mode="unweighted_entropy",
    )
    assert "snr" in r


def test_custom_scoring_callable():
    import ms_entropy as me
    lib = _make_library(5)
    query = lib[0]["peaks"].copy()
    r = calculate_entropy_similarity_with_snr(
        query, lib, query_precursor_mz=lib[0]["precursor_mz"],
        scoring_mode=me.calculate_entropy_similarity,
    )
    assert "snr" in r


def test_simple_array_library():
    """Library as plain ndarray list (pairwise scoring)."""
    rng = np.random.default_rng(99)
    lib = []
    for i in range(6):
        mz = np.sort(rng.uniform(60, 400, 6))
        intensity = rng.uniform(5, 100, 6)
        lib.append(np.column_stack([mz, intensity]).astype(np.float32))
    query = lib[2].copy()
    r = calculate_entropy_similarity_with_snr(query, lib)
    assert r["n_library"] == 6
    assert "snr" in r


# ---- Scoring mode: distance/ package methods ----

def test_scoring_mode_cosine():
    """Cosine similarity via distance/ package."""
    lib = _make_library(6)
    query = lib[0]["peaks"].copy()
    r = calculate_entropy_similarity_with_snr(
        query, lib, scoring_mode="cosine"
    )
    assert "snr" in r
    # Cosine similarity should be in [0, 1]
    assert np.all(r["all_scores"] >= 0) and np.all(r["all_scores"] <= 1)


def test_scoring_mode_dot_product():
    """Dot product similarity via distance/ package."""
    lib = _make_library(6)
    query = lib[0]["peaks"].copy()
    r = calculate_entropy_similarity_with_snr(
        query, lib, scoring_mode="dot_product"
    )
    assert "snr" in r
    assert np.all(r["all_scores"] >= 0) and np.all(r["all_scores"] <= 1)


def test_scoring_mode_euclidean():
    """Euclidean similarity via distance/ package."""
    lib = _make_library(6)
    query = lib[0]["peaks"].copy()
    r = calculate_entropy_similarity_with_snr(
        query, lib, scoring_mode="euclidean"
    )
    assert "snr" in r
    assert np.all(r["all_scores"] >= 0) and np.all(r["all_scores"] <= 1)


def test_scoring_mode_manhattan():
    """Manhattan similarity via distance/ package."""
    lib = _make_library(6)
    query = lib[0]["peaks"].copy()
    r = calculate_entropy_similarity_with_snr(
        query, lib, scoring_mode="manhattan"
    )
    assert "snr" in r


# ---- Distance estimation (fingerprint only) ----

def test_distance_method_fingerprint():
    """With SMILES, distance_method should be 'fingerprint'."""
    lib = _make_library(5, with_smiles=True)
    query = lib[0]["peaks"].copy()
    r = calculate_entropy_similarity_with_snr(
        query, lib, query_precursor_mz=lib[0]["precursor_mz"]
    )
    assert r["distance_method"] == "fingerprint"
    assert r["distance_warning"] is None
    d = r["estimated_distances"]
    assert np.all(d >= 0) and np.all(d <= 1), f"distances out of [0,1]: {d}"


def test_distance_method_fallback():
    """Without SMILES, distance_method should fall back to 1 - similarity."""
    lib = _make_library(5, with_smiles=False)
    query = lib[0]["peaks"].copy()
    r = calculate_entropy_similarity_with_snr(
        query, lib, query_precursor_mz=lib[0]["precursor_mz"]
    )
    assert r["distance_method"] == "1_minus_similarity"
    assert r["distance_warning"] is not None
    d = r["estimated_distances"]
    assert np.all(d >= 0) and np.all(d <= 1), f"distances out of [0,1]: {d}"


# ---- Error handling ----

def test_empty_library_raises():
    query = np.array([[100.0, 50.0]], dtype=np.float32)
    with pytest.raises(ValueError, match="at least 2"):
        calculate_entropy_similarity_with_snr(query, [])


def test_single_entry_raises():
    query = np.array([[100.0, 50.0]], dtype=np.float32)
    lib = [{"id": "X", "precursor_mz": 100.0,
            "peaks": np.array([[100.0, 40.0]], dtype=np.float32)}]
    with pytest.raises(ValueError, match="at least 2"):
        calculate_entropy_similarity_with_snr(query, lib)


def test_bad_scoring_name_raises():
    lib = _make_library(3)
    query = lib[0]["peaks"].copy()
    with pytest.raises(ValueError, match="Unknown scoring_mode"):
        calculate_entropy_similarity_with_snr(
            query, lib, query_precursor_mz=lib[0]["precursor_mz"],
            scoring_mode="bad_name",
        )


# ---- SNR behavior ----

def test_higher_snr_for_better_separation():
    """A clear match should have higher SNR than a marginal match."""
    lib = _make_library(10)
    query_clear = lib[2]["peaks"].copy()
    # Marginal: add noise to make query less distinct
    rng = np.random.default_rng(77)
    query_marginal = lib[5]["peaks"].copy()
    query_marginal[:, 0] += rng.normal(0, 0.5, query_marginal.shape[0])
    query_marginal = query_marginal.astype(np.float32)

    r_clear = calculate_entropy_similarity_with_snr(
        query_clear, lib, query_precursor_mz=lib[2]["precursor_mz"]
    )
    r_marg = calculate_entropy_similarity_with_snr(
        query_marginal, lib, query_precursor_mz=lib[5]["precursor_mz"]
    )

    # The self-match should have higher SNR
    assert r_clear["snr"] > r_marg["snr"], (
        f"Expected clear SNR ({r_clear['snr']:.2f}) > marginal SNR ({r_marg['snr']:.2f})"
    )


def test_lambda_is_deprecated_and_ignored():
    """lambda_ is deprecated — changing it should NOT affect SNR."""
    lib = _make_library(8)
    query = lib[0]["peaks"].copy()
    r_low = calculate_entropy_similarity_with_snr(
        query, lib, query_precursor_mz=lib[0]["precursor_mz"], lambda_=2.0,
    )
    r_high = calculate_entropy_similarity_with_snr(
        query, lib, query_precursor_mz=lib[0]["precursor_mz"], lambda_=20.0,
    )
    # lambda_ is ignored → SNRs must be equal
    assert np.isclose(r_low["snr"], r_high["snr"], rtol=0.01), (
        f"lambda_ should be ignored, but SNR differs: "
        f"low={r_low['snr']:.4f}, high={r_high['snr']:.4f}"
    )


# =====================================================================
# Unit tests for S³NR core (no ms_entropy dependency)
# =====================================================================

import numpy as np
import pytest

from mass_snr._core import (
    compute_structural_risk,
    compute_softmax_weights,
    compute_structural_noise,
    weighted_sem_snr,
    validate_inputs,
)


class TestStructuralRisk:
    """Tests for compute_structural_risk."""

    def test_zero_distance_gives_zero_risk(self):
        scores = np.array([0.8, 0.6, 0.9], dtype=np.float64)
        distances = np.array([0.0, 0.0, 0.0], dtype=np.float64)
        risk = compute_structural_risk(scores, distances, gamma=2.0)
        assert np.allclose(risk, 0.0)

    def test_unit_distance_preserves_score(self):
        scores = np.array([0.8, 0.6, 0.9], dtype=np.float64)
        distances = np.array([1.0, 1.0, 1.0], dtype=np.float64)
        risk = compute_structural_risk(scores, distances, gamma=2.0)
        assert np.allclose(risk, scores)

    def test_gamma_scaling(self):
        scores = np.array([0.5], dtype=np.float64)
        distances = np.array([0.5], dtype=np.float64)
        r1 = compute_structural_risk(scores, distances, gamma=1.0)
        r2 = compute_structural_risk(scores, distances, gamma=2.0)
        # Higher gamma → lower risk for d < 1
        assert r2[0] < r1[0]


class TestSoftmaxWeights:
    """Tests for compute_softmax_weights."""

    def test_weights_sum_to_one(self):
        risk = np.array([0.1, 0.5, 0.3, 0.9], dtype=np.float64)
        w = compute_softmax_weights(risk, alpha=10.0)
        assert np.isclose(np.sum(w), 1.0)

    def test_higher_risk_gets_higher_weight(self):
        risk = np.array([0.1, 0.5, 0.9], dtype=np.float64)
        w = compute_softmax_weights(risk, alpha=10.0)
        # Highest risk (0.9) should get the largest weight
        assert np.argmax(w) == np.argmax(risk)

    def test_uniform_risk_gives_uniform_weights(self):
        risk = np.array([0.5, 0.5, 0.5], dtype=np.float64)
        w = compute_softmax_weights(risk, alpha=10.0)
        assert np.allclose(w, 1.0 / 3.0)

    def test_higher_alpha_sharpens_distribution(self):
        risk = np.array([0.3, 0.7], dtype=np.float64)
        w_low = compute_softmax_weights(risk, alpha=1.0)
        w_high = compute_softmax_weights(risk, alpha=30.0)
        # Higher alpha → more extreme weight split
        ratio_low = w_low[1] / w_low[0]
        ratio_high = w_high[1] / w_high[0]
        assert ratio_high > ratio_low

    def test_no_overflow_at_high_alpha(self):
        """No overflow for alpha up to 30."""
        risk = np.array([0.1, 0.5, 0.9, 1.0], dtype=np.float64)
        for alpha in [10.0, 20.0, 30.0]:
            w = compute_softmax_weights(risk, alpha=alpha)
            assert np.all(np.isfinite(w))
            assert np.isclose(np.sum(w), 1.0)

    def test_all_zeros_risk_uniform_fallback(self):
        risk = np.zeros(5, dtype=np.float64)
        w = compute_softmax_weights(risk, alpha=10.0)
        assert np.allclose(w, 0.2)


class TestStructuralNoise:
    """Tests for compute_structural_noise (Softmax-weighted expectation)."""

    def test_zero_risk_gives_zero_noise(self):
        risk = np.zeros(10, dtype=np.float64)
        weights = compute_softmax_weights(risk, alpha=10.0)
        noise = compute_structural_noise(risk, weights)
        assert noise == 0.0

    def test_uniform_risk_average(self):
        risk = np.array([3.0, 3.0, 3.0], dtype=np.float64)
        weights = compute_softmax_weights(risk, alpha=10.0)
        noise = compute_structural_noise(risk, weights)
        # With uniform risk, weights are uniform → noise = mean = 3.0
        assert np.isclose(noise, 3.0)

    def test_softmax_emphasizes_outliers(self):
        risk_uniform = np.full(100, 1.0, dtype=np.float64)
        risk_spike = np.full(100, 1.0, dtype=np.float64)
        risk_spike[0] = 10.0  # single outlier

        w_uniform = compute_softmax_weights(risk_uniform, alpha=10.0)
        w_spike = compute_softmax_weights(risk_spike, alpha=10.0)

        noise_uniform = compute_structural_noise(risk_uniform, w_uniform)
        noise_spike = compute_structural_noise(risk_spike, w_spike)

        # The outlier should pull up the weighted expectation
        assert noise_spike > noise_uniform


class TestS3NR:
    """Tests for weighted_sem_snr (Robust S³NR formulation)."""

    def test_nearby_high_scorers_keep_noise_small_and_snr_high(self):
        """Only nearby molecules with high scores → low noise → high SNR."""
        s_target = 0.9
        scores = np.array([0.8, 0.7, 0.6], dtype=np.float64)
        dists = np.array([0.05, 0.05, 0.05], dtype=np.float64)
        r = weighted_sem_snr(s_target, scores, dists)
        # Noise should be small because distances are tiny
        assert r["structural_noise"] < 0.1
        # SNR should be high
        assert r["snr"] > 5.0

    def test_distant_high_scorer_decreases_snr(self):
        """Adding one distant high-scoring molecule decreases SNR."""
        s_target = 0.9
        # Background without the distant candidate
        scores_without = np.array([0.3, 0.2, 0.1], dtype=np.float64)
        dists_without = np.array([0.5, 0.5, 0.5], dtype=np.float64)
        r_without = weighted_sem_snr(s_target, scores_without, dists_without)

        # Background with one additional distant high scorer
        scores_with = np.array([0.3, 0.2, 0.1, 0.85], dtype=np.float64)
        dists_with = np.array([0.5, 0.5, 0.5, 0.95], dtype=np.float64)
        r_with = weighted_sem_snr(s_target, scores_with, dists_with)

        assert r_with["snr"] < r_without["snr"], (
            f"SNR with distant={r_with['snr']:.4f} should be < "
            f"SNR without={r_without['snr']:.4f}"
        )

    def test_many_distant_low_scorers_minimal_impact(self):
        """Many distant low-scoring molecules change SNR much less than
        a single distant high-scoring molecule does."""
        s_target = 0.9

        # ---- Baseline: small clean background ----
        scores_base = np.array([0.3, 0.2], dtype=np.float64)
        dists_base = np.array([0.5, 0.5], dtype=np.float64)
        r_base = weighted_sem_snr(s_target, scores_base, dists_base)

        # ---- Scenario A: add one distant HIGH scorer ----
        scores_one_bad = np.append(scores_base, 0.85)
        dists_one_bad = np.append(dists_base, 0.95)
        r_one_bad = weighted_sem_snr(s_target, scores_one_bad, dists_one_bad)

        # ---- Scenario B: add many distant LOW scorers ----
        rng = np.random.default_rng(123)
        many_low = rng.uniform(0.0, 0.1, size=1000)
        many_dists = rng.uniform(0.8, 1.0, size=1000)
        scores_many = np.concatenate([scores_base, many_low])
        dists_many = np.concatenate([dists_base, many_dists])
        r_many = weighted_sem_snr(s_target, scores_many, dists_many)

        # The single bad actor should reduce SNR much more than the many
        # low-scoring distant molecules
        delta_bad = abs(r_base["snr"] - r_one_bad["snr"])
        delta_many = abs(r_base["snr"] - r_many["snr"])

        assert delta_bad > delta_many, (
            f"One distant high scorer should hurt SNR more than many low scorers. "
            f"Δ(bad)={delta_bad:.4f}, Δ(many)={delta_many:.4f}"
        )

    def test_noise_increases_monotonically_with_higher_risk(self):
        """Replacing a moderate-risk molecule with a higher-risk one
        increases noise monotonically."""
        s_target = 0.9
        # Base: three moderate-risk background entries
        scores = np.array([0.3, 0.2, 0.15], dtype=np.float64)
        dists = np.array([0.5, 0.5, 0.5], dtype=np.float64)
        r_base = weighted_sem_snr(s_target, scores, dists, gamma=2.0, alpha=10.0)

        # Replace the lowest-risk entry with a higher-risk one
        scores_up = np.array([0.3, 0.2, 0.5], dtype=np.float64)
        dists_up = np.array([0.5, 0.5, 0.8], dtype=np.float64)
        r_up = weighted_sem_snr(s_target, scores_up, dists_up, gamma=2.0, alpha=10.0)

        assert r_up["structural_noise"] > r_base["structural_noise"], (
            f"Noise should increase: base={r_base['structural_noise']:.6f}, "
            f"up={r_up['structural_noise']:.6f}"
        )

    def test_no_overflow_at_high_alpha(self):
        """No overflow for alpha up to 30."""
        s_target = 0.9
        scores = np.array([0.5, 0.4, 0.6, 0.3], dtype=np.float64)
        dists = np.array([0.3, 0.5, 0.8, 0.9], dtype=np.float64)
        for alpha in [10.0, 20.0, 30.0]:
            r = weighted_sem_snr(s_target, scores, dists, alpha=alpha)
            assert np.isfinite(r["snr"])
            assert np.all(np.isfinite(r["weights"]))

    def test_deterministic(self):
        """Same inputs produce identical outputs."""
        s_target = 0.9
        scores = np.array([0.5, 0.4, 0.3, 0.2], dtype=np.float64)
        dists = np.array([0.1, 0.3, 0.7, 0.9], dtype=np.float64)

        r1 = weighted_sem_snr(s_target, scores, dists, gamma=2.0, alpha=10.0)
        r2 = weighted_sem_snr(s_target, scores, dists, gamma=2.0, alpha=10.0)

        assert r1["snr"] == r2["snr"]
        assert r1["structural_noise"] == r2["structural_noise"]
        assert np.allclose(r1["risk"], r2["risk"])
        assert np.allclose(r1["weights"], r2["weights"])

    def test_backward_compatible_keys(self):
        """All legacy keys are present in the returned dict."""
        s_target = 0.85
        scores = np.array([0.3, 0.2, 0.1], dtype=np.float64)
        dists = np.array([0.5, 0.5, 0.5], dtype=np.float64)
        r = weighted_sem_snr(s_target, scores, dists)

        legacy_keys = [
            "s_target", "mu_w", "var_w", "std_w", "se_w",
            "n_eff", "snr", "base_snr", "se_regularized",
            "se_floor", "weights", "weight_sum", "variance_mode",
        ]
        for key in legacy_keys:
            assert key in r, f"Missing legacy key: {key}"

    def test_weights_is_array_weight_sum_is_one(self):
        """weights is a numpy array and weight_sum equals 1.0."""
        s_target = 0.85
        scores = np.array([0.3, 0.2, 0.1], dtype=np.float64)
        dists = np.array([0.5, 0.5, 0.5], dtype=np.float64)
        r = weighted_sem_snr(s_target, scores, dists)

        assert isinstance(r["weights"], np.ndarray)
        assert len(r["weights"]) == len(scores)
        assert np.isclose(r["weight_sum"], 1.0)
        assert np.isclose(np.sum(r["weights"]), 1.0)

    def test_deprecated_params_ignored(self):
        """lambda_, variance_mode, and se_floor are ignored."""
        s_target = 0.85
        scores = np.array([0.3, 0.2, 0.1], dtype=np.float64)
        dists = np.array([0.5, 0.5, 0.5], dtype=np.float64)

        r1 = weighted_sem_snr(s_target, scores, dists, lambda_=8.0)
        r2 = weighted_sem_snr(s_target, scores, dists, lambda_=999.0)
        assert r1["snr"] == r2["snr"]

        r3 = weighted_sem_snr(s_target, scores, dists, variance_mode="naive")
        r4 = weighted_sem_snr(s_target, scores, dists, variance_mode="corrected")
        assert r3["snr"] == r4["snr"]

    def test_new_keys_present(self):
        """New S³NR-specific keys are present."""
        s_target = 0.85
        scores = np.array([0.3, 0.2, 0.1], dtype=np.float64)
        dists = np.array([0.5, 0.5, 0.5], dtype=np.float64)
        r = weighted_sem_snr(s_target, scores, dists)

        assert "signal" in r
        assert "structural_noise" in r
        assert "risk" in r
        assert "gamma" in r
        assert "alpha" in r
        assert "snr_raw" in r
        assert "snr_max" in r
        assert r["gamma"] == 2.0  # default
        assert r["alpha"] == 10.0  # default
        assert r["snr_max"] == 1000.0  # default
        assert r["variance_mode"] == "softmax_structural_noise"
        # snr should be bounded
        assert 0.0 <= r["snr"] < r["snr_max"]
        # base_snr should equal snr_raw (pre-saturation)
        assert r["base_snr"] == r["snr_raw"]

    def test_gamma_parameter(self):
        """Custom gamma changes the result."""
        s_target = 0.9
        scores = np.array([0.5, 0.4, 0.6], dtype=np.float64)
        dists = np.array([0.3, 0.3, 0.8], dtype=np.float64)

        r_low = weighted_sem_snr(s_target, scores, dists, gamma=1.0)
        r_high = weighted_sem_snr(s_target, scores, dists, gamma=4.0)

        # Higher gamma penalises distance more → different noise → different SNR
        assert r_high["structural_noise"] != r_low["structural_noise"]
        assert r_high["snr"] != r_low["snr"]

    def test_alpha_parameter(self):
        """Custom alpha changes the result."""
        s_target = 0.9
        scores = np.array([0.5, 0.4, 0.6], dtype=np.float64)
        dists = np.array([0.3, 0.3, 0.8], dtype=np.float64)

        r_low = weighted_sem_snr(s_target, scores, dists, alpha=1.0)
        r_high = weighted_sem_snr(s_target, scores, dists, alpha=30.0)

        # Different alpha → different weight distribution → different noise
        assert r_high["structural_noise"] != r_low["structural_noise"]
        assert r_high["snr"] != r_low["snr"]


class TestValidation:
    """Tests for validate_inputs."""

    def test_empty_scores_raises(self):
        with pytest.raises(ValueError, match="empty"):
            validate_inputs(0.9, np.array([]), np.array([0.5]))

    def test_empty_distances_raises(self):
        with pytest.raises(ValueError, match="empty"):
            validate_inputs(0.9, np.array([0.5]), np.array([]))

    def test_length_mismatch_raises(self):
        with pytest.raises(ValueError, match="Length mismatch"):
            validate_inputs(0.9, np.array([0.5, 0.3]), np.array([0.1]))

    def test_non_finite_target_raises(self):
        with pytest.raises(ValueError, match="finite"):
            validate_inputs(np.nan, np.array([0.5]), np.array([0.1]))

    def test_non_finite_scores_raises(self):
        with pytest.raises(ValueError, match="non-finite"):
            validate_inputs(0.9, np.array([0.5, np.inf]), np.array([0.1, 0.2]))

    def test_distance_out_of_bounds_raises(self):
        with pytest.raises(ValueError, match="Distances must be"):
            validate_inputs(0.9, np.array([0.5]), np.array([1.5]))

    def test_non_array_raises(self):
        with pytest.raises(TypeError):
            validate_inputs(0.9, [0.5, 0.3], [0.1, 0.2])

    def test_2d_array_raises(self):
        with pytest.raises(ValueError, match="1D"):
            validate_inputs(0.9, np.array([[0.5]]), np.array([[0.1]]))
