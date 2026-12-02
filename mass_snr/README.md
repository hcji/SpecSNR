# MassSNR

**Spectral Similarity + Weighted SEM-SNR Confidence**

Single-function API: search an unknown query spectrum against a library with
any supported scoring mode (`ms_entropy` entropy, or ~50 methods from the
`distance/` package), then compute a calibrated confidence score (S³NR) for
the top-1 hit — optionally with a permutation p-value.

> Renamed: `calculate_entropy_similarity_with_snr` → `calculate_similarity_with_snr`
> (entropy is only one of the supported scoring modes).  The old name is kept
> as a deprecated alias.

## Quick Start

```bash
pip install ms_entropy numpy        # ms_entropy only needed for entropy modes
```

```python
import numpy as np
from mass_snr import calculate_similarity_with_snr

# Query spectrum
query = np.array([[150.0, 100.0], [200.0, 50.0]], dtype=np.float32)

# Library (FlashEntropySearch / ms_entropy format)
library = [
    {"id": "aspirin", "precursor_mz": 180.0, "smiles": "CC(=O)Oc1ccccc1C(=O)O",
     "peaks": np.array([[120.0, 80.0], [180.0, 60.0]], dtype=np.float32)},
    {"id": "caffeine", "precursor_mz": 195.0, "smiles": "Cn1cnc2c1c(=O)n(C)c(=O)n2C",
     "peaks": np.array([[138.0, 90.0], [195.0, 70.0]], dtype=np.float32)},
]

result = calculate_similarity_with_snr(query, library, query_precursor_mz=180.0)
print(f"Best match: {result['top_id']}")
print(f"SNR: {result['snr']:.2f}")
print(f"Confidence: {result['confidence_level']}")

# Optional permutation p-value (requires SMILES + RDKit)
result = calculate_similarity_with_snr(
    query, library, query_precursor_mz=180.0,
    estimate_p_value=True, n_permutations=100, p_value_seed=42,
)
print(f"p = {result['p_value']:.3f}")
```

## API

```python
calculate_similarity_with_snr(
    query_peaks: np.ndarray,           # (n_peaks, 2) float32 [m/z, intensity]
    library_spectra: list,             # list of dict or list of ndarray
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
) -> dict
```

`ms_entropy` is imported lazily: it is only required for
`scoring_mode="entropy"` / `"unweighted_entropy"` (and the
FlashEntropySearch path).  Distance-package scoring modes work without it.

### Library format (identical to ms_entropy)

1. **FlashEntropySearch dicts** (recommended): `{"precursor_mz": float, "peaks": ndarray, "id"?: str, "smiles"?: str}`
2. **Simple arrays**: plain `ndarray` of shape `(n_peaks, 2)` float32

### Scoring modes

| `scoring_mode=` | Backend |
|---|---|
| `"entropy"` (default) | `ms_entropy.calculate_entropy_similarity` |
| `"unweighted_entropy"` | `ms_entropy.calculate_unweighted_entropy_similarity` |
| `"cosine"` | Cosine similarity (distance/ package) |
| `"euclidean"` | Euclidean similarity (distance/ package) |
| `"dot_product"` | Dot product similarity (distance/ package) |
| `"manhattan"` | Manhattan similarity (distance/ package) |
| `"..."` | Any of ~50 methods from `distance/` package |
| any `callable` | Custom function `(peaks_a, peaks_b, tol, clean, **kw) -> float` |

Available spectral methods from the `distance/` package:
`entropy`, `tsallis_entropy`, `unweighted_entropy`, `euclidean`, `manhattan`,
`chebyshev`, `squared_euclidean`, `fidelity`, `matusita`, `squared_chord`,
`bhattacharya_1`, `bhattacharya_2`, `harmonic_mean`,
`probabilistic_symmetric_chi_squared`, `ruzicka`, `roberts`, `intersection`,
`motyka`, `canberra`, `baroni_urbani_buser`, `penrose_size`, `mean_character`,
`lorentzian`, `penrose_shape`, `clark`, `hellinger`,
`whittaker_index_of_association`, `symmetric_chi_squared`, `pearson_correlation`,
`improved_similarity`, `absolute_value`, `dot_product`, `cosine`,
`dot_product_reverse`, `spectral_contrast_angle`, `wave_hedges`, `jaccard`,
`dice`, `inner_product`, `divergence`, `avg_l`, `vicis_symmetric_chi_squared_3`,
`ms_for_id_v1`, `ms_for_id`, `weighted_dot_product`

### Distance estimation

Background distances for SNR weighting are estimated via:
- **Molecular fingerprints** (Tanimoto distance) when `"smiles"` keys are present in library entries (requires RDKit)
- **Fallback**: `d = 1 - similarity` when SMILES are unavailable

### Permutation p-value (`estimate_p_value=True`, default off)

The p-value answers: *would the real top-1 S³NR also be reached if its
structure were not the true one?*  Null model (**top-1 removed + shuffled**):

1. remove the real top-1 candidate from the set;
2. the best remaining candidate becomes the target;
3. shuffle the structures of the remaining candidates;
4. recompute S³NR; repeat `n_permutations` times (default **100**).

```
p = (1 + #{null >= real_snr}) / (n_perm + 1)
```

Both the observed and null S³NR are **uncapped (raw)** by default
(`p_value_use_raw_snr=True`).  This is important when the saturated SNR
reaches 1000: if real and null both hit the cap, `null >= real` ties force
`p = 1`; the raw comparison preserves their ordering.  Set
`p_value_use_raw_snr=False` to reproduce the old saturated p-values.

Requirements: every library entry must carry a valid `smiles` and RDKit must
be installed (otherwise `p_value = NaN` with `p_value_reason`).
`p_value_seed` makes the permutations reproducible;
`return_p_value_null=True` adds the raw null array.

Low-level entry point:

```python
from mass_snr import estimate_pvalue_top1_removed

res = estimate_pvalue_top1_removed(
    s_target=0.9, background_scores=bg_scores, real_snr=snr,
    candidate_fingerprints=fps,     # original candidate order
    target_index=top_index,         # where the real top-1 sits (default 0)
    n_perm=100, seed=42,
    use_raw_snr=True,               # default: uncapped real + null SNR
)
print(res["p_value"], res["p_value_null_median"])
```

`candidate_fingerprints` is an `(n_candidates, n_bits)` matrix in original
candidate order (`background_scores` excludes the target); `None` rows mean
missing structures and fall back to `1 - score`.  Alternatively pass a
precomputed `pairwise_distances` matrix.  The SNR function
(`weighted_sem_snr`) stays a pure SNR calculator; the p-value is computed by
the API or by this standalone function (which owns the candidate set,
top-1 identity and permutation logic).

### Return value

| Key | Type | Description |
|---|---|---|
| `top_score` | float | Best similarity score |
| `top_index` | int | Index of the best match in `library_spectra` |
| `top_id` | str/None | Identifier of best match |
| `top_precursor_mz` | float/None | Precursor m/z of best match |
| `snr` | float | Soft-capped Weighted SEM-SNR confidence (0–1000) |
| `snr_raw` | float | Uncapped S³NR before soft saturation |
| `n_eff` | float | Effective background size |
| `se_w` | float | Weighted standard error |
| `confidence_level` | str | `"high"` (\>5), `"medium"` (\>2), `"low"` |
| `all_scores` | ndarray | All similarity scores (library order) |
| `distance_method` | str | `"fingerprint"` or `"1_minus_similarity"` |
| `distance_warning` | str/None | Caveats about distance estimates |
| `estimated_distances` | ndarray | The distance vector used for weighting |
| `p_value` | float | Permutation p-value (only with `estimate_p_value=True`; NaN if unavailable) |
| `p_value_method` | str | `"top1_removed_shuffle"` |
| `p_value_n_perm` | int | Number of shuffles |
| `p_value_n_ge` | int | Number of null SNRs ≥ the real SNR |
| `p_value_null_mean` / `_median` / `_p95` | float | Null SNR summary |
| `p_value_null` | ndarray | Raw null SNRs (with `return_p_value_null=True`) |
| `p_value_snr_mode` | str | `"raw"` (default) or `"saturated"` |
| `p_value_real_snr` | float | Observed SNR actually used for the comparison |
| `p_value_reason` | str | Why `p_value` is NaN (when it is) |

## Confidence Heuristics

| SNR | Confidence | Interpretation |
|---|---|---|
| > 5.0 | high | Confident identification |
| 2.0 – 5.0 | medium | Tentative; manual inspection advised |
| < 2.0 | low | Unreliable without orthogonal evidence |

## Files

```
mass_snr/
├── _api.py              # Main API (any scoring mode + optional p-value)
├── _core.py             # Weighted SEM-SNR + top-1-removed p-value
├── _fingerprint.py      # RDKit fingerprint helpers (optional)
├── demo.py
├── test_mass_snr.py
├── test_pvalue.py       # Tests for the permutation p-value
├── requirements.txt
└── README.md
```
