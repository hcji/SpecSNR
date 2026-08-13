# MassSNR

**Entropy Similarity + Weighted SEM-SNR Confidence**

Single-function API: search an unknown query spectrum against a library
via `ms_entropy` or the `distance/` package, then compute a statistically
principled confidence score for the top-1 hit.

## Quick Start

```bash
pip install ms_entropy numpy
```

```python
import numpy as np
from mass_snr import calculate_entropy_similarity_with_snr

# Query spectrum
query = np.array([[150.0, 100.0], [200.0, 50.0]], dtype=np.float32)

# Library (ms_entropy-compatible format)
library = [
    {"id": "aspirin", "precursor_mz": 180.0,
     "peaks": np.array([[120.0, 80.0], [180.0, 60.0]], dtype=np.float32)},
    {"id": "caffeine", "precursor_mz": 195.0,
     "peaks": np.array([[138.0, 90.0], [195.0, 70.0]], dtype=np.float32)},
]

result = calculate_entropy_similarity_with_snr(query, library)
print(f"Best match: {result['top_id']}")
print(f"SNR: {result['snr']:.2f}")
print(f"Confidence: {result['confidence_level']}")
```

## API

```python
calculate_entropy_similarity_with_snr(
    query_peaks: np.ndarray,          # (n_peaks, 2) float32 [m/z, intensity]
    library_spectra: list,             # list of dict or list of ndarray
    ms2_tolerance_in_da: float = 0.02,
    scoring_mode: str | callable = "entropy",
    lambda_: float = 8.0,
    variance_mode: str = "corrected",
    clean_spectra: bool = True,
    fp_type: str = "morgan",
    fp_radius: int = 2,
    fp_nbits: int = 2048,
    **scoring_kwargs,
) -> dict
```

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

### Return value

| Key | Type | Description |
|---|---|---|
| `top_score` | float | Best similarity score |
| `top_id` | str/None | Identifier of best match |
| `snr` | float | Weighted SEM-SNR confidence |
| `n_eff` | float | Effective background size |
| `se_w` | float | Weighted standard error |
| `confidence_level` | str | `"high"` (\>5), `"medium"` (\>2), `"low"` |
| `all_scores` | ndarray | All similarity scores (library order) |
| `distance_method` | str | `"fingerprint"` or `"1_minus_similarity"` |
| `distance_warning` | str/None | Caveats about distance estimates |
| `estimated_distances` | ndarray | The distance vector used for weighting |

## Confidence Heuristics

| SNR | Confidence | Interpretation |
|---|---|---|
| > 5.0 | high | Confident identification |
| 2.0 – 5.0 | medium | Tentative; manual inspection advised |
| < 2.0 | low | Unreliable without orthogonal evidence |

## Files

```
mass_snr/
├── _api.py              # Main API
├── _core.py             # Weighted SEM-SNR computation
├── _fingerprint.py      # RDKit fingerprint helpers (optional)
├── demo.py
├── test_mass_snr.py
├── requirements.txt
└── README.md
```
