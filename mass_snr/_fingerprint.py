"""
Molecular fingerprint helpers (optional RDKit dependency).

Provides Tanimoto-distance computation from SMILES for chemical
distance estimation. Falls back gracefully when RDKit is absent.

The 2D fingerprints below are exposed through the public API's
``fp_type`` parameter with ``"morgan"`` as the default.  For the 3D
descriptors used in the fingerprint-comparison analysis (RDF and E3FP),
see ``scripts/fingerprint_descriptors.py``.
"""

from __future__ import annotations

import numpy as np

SUPPORTED_FP_TYPES = {
    "morgan": "Morgan circular fingerprint (radius=2, 2048 bits)",
    "morgan_feat": "Morgan with feature-based invariants",
    "maccs": "MACCS keys (166 bits)",
    "topological": "RDKit topological fingerprint",
    "atompair": "Atom pair fingerprint",
}


def _rdkit():
    try:
        from rdkit import Chem
        from rdkit.Chem import AllChem, MACCSkeys, DataStructs, rdMolDescriptors, rdFingerprintGenerator
        return Chem, AllChem, MACCSkeys, DataStructs, rdMolDescriptors, rdFingerprintGenerator
    except ImportError:
        raise ImportError("RDKit required. Install: pip install rdkit")


def smiles_to_fp(smiles: str, fp_type: str = "morgan",
                 radius: int = 2, n_bits: int = 2048) -> np.ndarray:
    """SMILES → binary fingerprint vector."""
    Chem, AllChem, MACCSkeys, DataStructs, rdMolDescriptors, rdFingerprintGenerator = _rdkit()
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Invalid SMILES: '{smiles}'")
    ft = fp_type.lower()
    if ft == "morgan":
        fp = rdFingerprintGenerator.GetMorganGenerator(
            radius=radius, fpSize=n_bits).GetFingerprint(mol)
    elif ft == "morgan_feat":
        fp = rdFingerprintGenerator.GetMorganGenerator(
            radius=radius, fpSize=n_bits,
            atomInvariantsGenerator=rdFingerprintGenerator.GetMorganFeatureAtomInvGen()
        ).GetFingerprint(mol)
    elif ft == "maccs":
        fp = MACCSkeys.GenMACCSKeys(mol)
    elif ft == "topological":
        fp = Chem.RDKFingerprint(mol)
    elif ft == "atompair":
        fp = rdMolDescriptors.GetHashedAtomPairFingerprintAsBitVect(mol, nBits=n_bits)
    else:
        raise ValueError(f"Unknown fp_type '{fp_type}'. Options: {list(SUPPORTED_FP_TYPES)}")
    arr = np.zeros(fp.GetNumBits(), dtype=np.int8)
    DataStructs.ConvertToNumpyArray(fp, arr)
    return arr


def tanimoto_similarity(fp_a: np.ndarray, fp_b: np.ndarray) -> float:
    """Tanimoto = |A∩B| / |A∪B|

    The intersection avoids ``np.dot`` (BLAS dot aborts the interpreter in
    some environments); integer fingerprints use a bitwise AND.
    """
    a = np.asarray(fp_a)
    b = np.asarray(fp_b)
    if np.issubdtype(a.dtype, np.integer) and np.issubdtype(b.dtype, np.integer):
        intersection = float(np.count_nonzero(a & b))
    else:
        intersection = float(np.sum(a.astype(np.float64) * b.astype(np.float64)))
    union = float(np.sum(a)) + float(np.sum(b)) - intersection
    return intersection / union if union > 0 else 0.0


def compute_distance_vector(
    reference_smiles: str,
    library_smiles: list[str],
    fp_type: str = "morgan",
    radius: int = 2,
    n_bits: int = 2048,
) -> np.ndarray:
    """Distances from reference compound to each library entry (Tanimoto)."""
    n = len(library_smiles)
    if n == 0:
        raise ValueError("library_smiles is empty")
    ref_fp = smiles_to_fp(reference_smiles, fp_type, radius, n_bits)
    dists = np.zeros(n, dtype=np.float64)
    for i, smi in enumerate(library_smiles):
        fp_i = smiles_to_fp(smi, fp_type, radius, n_bits)
        dists[i] = 1.0 - tanimoto_similarity(ref_fp, fp_i)
    # Ensure self-distance = 0
    for i, smi in enumerate(library_smiles):
        if smi == reference_smiles:
            dists[i] = 0.0
    return dists
