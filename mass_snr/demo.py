#!/usr/bin/env python3
"""Demo: calculate_entropy_similarity_with_snr"""

import numpy as np
from mass_snr import calculate_entropy_similarity_with_snr


def main():
    print("=" * 60)
    print("  MassSNR — Demo")
    print("=" * 60)

    # ---- Library (FlashEntropySearch format) ----
    library = [
        {"id": "aspirin", "precursor_mz": 180.0,
         "peaks": np.array([[120.0, 80.0], [138.0, 40.0], [180.0, 60.0]], dtype=np.float32)},
        {"id": "caffeine", "precursor_mz": 195.0,
         "peaks": np.array([[110.0, 20.0], [138.0, 90.0], [195.0, 70.0]], dtype=np.float32)},
        {"id": "ibuprofen", "precursor_mz": 206.0,
         "peaks": np.array([[119.0, 30.0], [161.0, 80.0], [206.0, 50.0]], dtype=np.float32)},
        {"id": "acetaminophen", "precursor_mz": 152.0,
         "peaks": np.array([[109.0, 70.0], [152.0, 50.0]], dtype=np.float32)},
        {"id": "naproxen", "precursor_mz": 230.0,
         "peaks": np.array([[170.0, 40.0], [185.0, 90.0], [230.0, 30.0]], dtype=np.float32)},
    ]

    # ---- Sub-case 1: Query ≈ Caffeine ----
    print("\n--- Query ≈ Caffeine (clear match) ---")
    query_caff = np.array([[138.0, 88.0], [195.0, 68.0]], dtype=np.float32)
    r = calculate_entropy_similarity_with_snr(
        query_caff, library, query_precursor_mz=195.0
    )
    print(f"  Top: {r['top_id']}, score={r['top_score']:.4f}, "
          f"SNR={r['snr']:.2f}, conf={r['confidence_level']}")

    # ---- Sub-case 2: Query ≈ Ibuprofen (unweighted_entropy scoring) ----
    print("\n--- Query ≈ Ibuprofen (unweighted_entropy scoring_mode) ---")
    query_ibu = np.array([[119.0, 32.0], [161.0, 78.0]], dtype=np.float32)
    r = calculate_entropy_similarity_with_snr(
        query_ibu, library, query_precursor_mz=206.0,
        scoring_mode="unweighted_entropy",
    )
    print(f"  Top: {r['top_id']}, score={r['top_score']:.4f}, "
          f"SNR={r['snr']:.2f}, conf={r['confidence_level']}")

    # ---- Sub-case 3: Cosine scoring mode ----
    print("\n--- Query ≈ Caffeine (cosine scoring_mode) ---")
    r = calculate_entropy_similarity_with_snr(
        query_caff, library, query_precursor_mz=195.0, scoring_mode="cosine",
    )
    print(f"  Top: {r['top_id']}, score={r['top_score']:.4f}, "
          f"SNR={r['snr']:.2f}, conf={r['confidence_level']}")

    # ---- Sub-case 4: Ambiguous query ----
    print("\n--- Ambiguous query (no clear match) ---")
    query_ambig = np.array([[120.0, 50.0], [160.0, 60.0]], dtype=np.float32)
    r = calculate_entropy_similarity_with_snr(
        query_ambig, library, query_precursor_mz=160.0,
    )
    print(f"  Top: {r['top_id']}, score={r['top_score']:.4f}, "
          f"SNR={r['snr']:.2f}, conf={r['confidence_level']}")

    print(f"\n  ▶ distance_method used: {r['distance_method']}")
    if r['distance_warning']:
        print(f"  ⚠ {r['distance_warning']}")

    print("\n" + "=" * 60)
    print("  Demo complete.")
    print("=" * 60)


if __name__ == "__main__":
    main()
