"""MassSNR — Spectral Similarity with Weighted SEM-SNR Confidence."""

from ._api import calculate_entropy_similarity_with_snr, calculate_similarity_with_snr
from ._core import estimate_pvalue_top1_removed, weighted_sem_snr

__all__ = [
    "calculate_similarity_with_snr",
    # Deprecated alias kept for backward compatibility
    "calculate_entropy_similarity_with_snr",
    "weighted_sem_snr",
    "estimate_pvalue_top1_removed",
]
__version__ = "0.1.0"
