"""Amino-acid change features for missense variant pathogenicity prediction.

Phase 1 (MVP) features are computed from the amino-acid substitution alone:
BLOSUM62 score, Grantham distance, and physicochemical property deltas.
Phase 2 will add protein language model (ESM2) embeddings; the feature
matrix builder is structured so those columns can be appended without
changing the training code.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

AA3_TO_1 = {
    "Ala": "A", "Arg": "R", "Asn": "N", "Asp": "D", "Cys": "C",
    "Gln": "Q", "Glu": "E", "Gly": "G", "His": "H", "Ile": "I",
    "Leu": "L", "Lys": "K", "Met": "M", "Phe": "F", "Pro": "P",
    "Ser": "S", "Thr": "T", "Trp": "W", "Tyr": "Y", "Val": "V",
}
AA_ORDER = "ARNDCQEGHILKMFPSTWYV"

# BLOSUM62 substitution matrix (Henikoff & Henikoff, PNAS 1992), rows/cols
# in AA_ORDER.
_BLOSUM62_ROWS = [
    [4, -1, -2, -2, 0, -1, -1, 0, -2, -1, -1, -1, -1, -2, -1, 1, 0, -3, -2, 0],
    [-1, 5, 0, -2, -3, 1, 0, -2, 0, -3, -2, 2, -1, -3, -2, -1, -1, -3, -2, -3],
    [-2, 0, 6, 1, -3, 0, 0, 0, 1, -3, -3, 0, -2, -3, -2, 1, 0, -4, -2, -3],
    [-2, -2, 1, 6, -3, 0, 2, -1, -1, -3, -4, -1, -3, -3, -1, 0, -1, -4, -3, -3],
    [0, -3, -3, -3, 9, -3, -4, -3, -3, -1, -1, -3, -1, -2, -3, -1, -1, -2, -2, -1],
    [-1, 1, 0, 0, -3, 5, 2, -2, 0, -3, -2, 1, 0, -3, -1, 0, -1, -2, -1, -2],
    [-1, 0, 0, 2, -4, 2, 5, -2, 0, -3, -3, 1, -2, -3, -1, 0, -1, -3, -2, -2],
    [0, -2, 0, -1, -3, -2, -2, 6, -2, -4, -4, -2, -3, -3, -2, 0, -2, -2, -3, -3],
    [-2, 0, 1, -1, -3, 0, 0, -2, 8, -3, -3, -1, -2, -1, -2, -1, -2, -2, 2, -3],
    [-1, -3, -3, -3, -1, -3, -3, -4, -3, 4, 2, -3, 1, 0, -3, -2, -1, -3, -1, 3],
    [-1, -2, -3, -4, -1, -2, -3, -4, -3, 2, 4, -2, 2, 0, -3, -2, -1, -2, -1, 1],
    [-1, 2, 0, -1, -3, 1, 1, -2, -1, -3, -2, 5, -1, -3, -1, 0, -1, -3, -2, -2],
    [-1, -1, -2, -3, -1, 0, -2, -3, -2, 1, 2, -1, 5, 0, -2, -1, -1, -1, -1, 1],
    [-2, -3, -3, -3, -2, -3, -3, -3, -1, 0, 0, -3, 0, 6, -4, -2, -2, 1, 3, -1],
    [-1, -2, -2, -1, -3, -1, -1, -2, -2, -3, -3, -1, -2, -4, 7, -1, -1, -4, -3, -2],
    [1, -1, 1, 0, -1, 0, 0, 0, -1, -2, -2, 0, -1, -2, -1, 4, 1, -3, -2, -2],
    [0, -1, 0, -1, -1, -1, -1, -2, -2, -1, -1, -1, -1, -2, -1, 1, 5, -2, -2, 0],
    [-3, -3, -4, -4, -2, -2, -3, -2, -2, -3, -2, -3, -1, 1, -4, -3, -2, 11, 2, -3],
    [-2, -2, -2, -3, -2, -1, -2, -3, 2, -1, -1, -2, -1, 3, -3, -2, -2, 2, 7, -1],
    [0, -3, -3, -3, -1, -2, -2, -3, -3, 3, 1, -2, 1, -1, -2, -2, 0, -3, -1, 4],
]
BLOSUM62 = {
    (a, b): _BLOSUM62_ROWS[i][j]
    for i, a in enumerate(AA_ORDER)
    for j, b in enumerate(AA_ORDER)
}

# Grantham distances (Grantham, Science 1974), rows/cols in AA_ORDER.
_GRANTHAM_ROWS = [
    [0, 112, 111, 126, 195, 113, 125, 60, 86, 94, 96, 106, 84, 113, 27, 99, 58, 148, 112, 64],
    [112, 0, 86, 96, 180, 43, 54, 125, 29, 97, 102, 26, 91, 97, 103, 110, 71, 101, 77, 96],
    [111, 86, 0, 23, 139, 46, 42, 80, 68, 149, 153, 94, 142, 158, 91, 46, 65, 174, 143, 133],
    [126, 96, 23, 0, 154, 61, 45, 94, 81, 168, 172, 101, 160, 177, 108, 65, 85, 181, 160, 152],
    [195, 180, 139, 154, 0, 154, 149, 159, 174, 198, 198, 202, 196, 205, 169, 112, 149, 215, 194, 194],
    [113, 43, 46, 61, 154, 0, 29, 87, 24, 109, 113, 53, 101, 116, 76, 68, 42, 130, 99, 96],
    [125, 54, 42, 45, 149, 29, 0, 98, 40, 134, 138, 56, 126, 140, 93, 80, 65, 152, 122, 121],
    [60, 125, 80, 94, 159, 87, 98, 0, 98, 135, 138, 127, 127, 153, 42, 56, 59, 184, 147, 109],
    [86, 29, 68, 81, 174, 24, 40, 98, 0, 94, 99, 32, 87, 100, 77, 89, 47, 115, 83, 84],
    [94, 97, 149, 168, 198, 109, 134, 135, 94, 0, 5, 102, 10, 21, 95, 142, 89, 61, 33, 29],
    [96, 102, 153, 172, 198, 113, 138, 138, 99, 5, 0, 107, 15, 22, 98, 145, 92, 61, 36, 32],
    [106, 26, 94, 101, 202, 53, 56, 127, 32, 102, 107, 0, 95, 102, 103, 121, 78, 110, 85, 97],
    [84, 91, 142, 160, 196, 101, 126, 127, 87, 10, 15, 95, 0, 28, 87, 135, 81, 67, 36, 21],
    [113, 97, 158, 177, 205, 116, 140, 153, 100, 21, 22, 102, 28, 0, 114, 155, 103, 40, 22, 50],
    [27, 103, 91, 108, 169, 76, 93, 42, 77, 95, 98, 103, 87, 114, 0, 74, 38, 147, 110, 68],
    [99, 110, 46, 65, 112, 68, 80, 56, 89, 142, 145, 121, 135, 155, 74, 0, 58, 177, 144, 124],
    [58, 71, 65, 85, 149, 42, 65, 59, 47, 89, 92, 78, 81, 103, 38, 58, 0, 128, 92, 69],
    [148, 101, 174, 181, 215, 130, 152, 184, 115, 61, 61, 110, 67, 40, 147, 177, 128, 0, 37, 88],
    [112, 77, 143, 160, 194, 99, 122, 147, 83, 33, 36, 85, 36, 22, 110, 144, 92, 37, 0, 55],
    [64, 96, 133, 152, 194, 96, 121, 109, 84, 29, 32, 97, 21, 50, 68, 124, 69, 88, 55, 0],
]
GRANTHAM = {
    (a, b): _GRANTHAM_ROWS[i][j]
    for i, a in enumerate(AA_ORDER)
    for j, b in enumerate(AA_ORDER)
}

# Physicochemical properties per amino acid.
# hydrophobicity: Kyte-Doolittle; volume: Zamyatnin (A^3);
# charge: formal charge at pH 7 (His ~ +0.1); polarity: Grantham polarity.
PROPERTIES = {
    #      hydro  volume  charge  polarity
    "A": (1.8, 88.6, 0.0, 8.1), "R": (-4.5, 173.4, 1.0, 10.5),
    "N": (-3.5, 114.1, 0.0, 11.6), "D": (-3.5, 111.1, -1.0, 13.0),
    "C": (2.5, 108.5, 0.0, 5.5), "Q": (-3.5, 143.8, 0.0, 10.5),
    "E": (-3.5, 138.4, -1.0, 12.3), "G": (-0.4, 60.1, 0.0, 9.0),
    "H": (-3.2, 153.2, 0.1, 10.4), "I": (4.5, 166.7, 0.0, 5.2),
    "L": (3.8, 166.7, 0.0, 4.9), "K": (-3.9, 168.6, 1.0, 11.3),
    "M": (1.9, 162.9, 0.0, 5.7), "F": (2.8, 189.9, 0.0, 5.2),
    "P": (-1.6, 112.7, 0.0, 8.0), "S": (-0.8, 89.0, 0.0, 9.2),
    "T": (-0.7, 116.1, 0.0, 8.6), "W": (-0.9, 227.8, 0.0, 5.4),
    "Y": (-1.3, 193.6, 0.0, 6.2), "V": (4.2, 140.0, 0.0, 5.9),
}
_PROP_NAMES = ["hydrophobicity", "volume", "charge", "polarity"]


def substitution_features(wt: str, mut: str) -> dict:
    """Features for one amino-acid substitution (single-letter codes)."""
    feats = {
        "blosum62": BLOSUM62[(wt, mut)],
        "grantham": GRANTHAM[(wt, mut)],
    }
    for i, name in enumerate(_PROP_NAMES):
        delta = PROPERTIES[mut][i] - PROPERTIES[wt][i]
        feats[f"delta_{name}"] = delta
        feats[f"abs_delta_{name}"] = abs(delta)
    feats["charge_change_class"] = float(
        (PROPERTIES[wt][2] == 0) != (PROPERTIES[mut][2] == 0)
        or np.sign(PROPERTIES[wt][2]) != np.sign(PROPERTIES[mut][2])
    )
    feats["wt_is_glycine"] = float(wt == "G")
    feats["wt_is_proline"] = float(wt == "P")
    feats["mut_is_proline"] = float(mut == "P")
    feats["involves_cysteine"] = float(wt == "C" or mut == "C")
    return feats


def build_feature_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Build the phase-1 feature matrix from a processed variant table.

    Expected columns: wt_aa, mut_aa (single letter), position.
    Phase 2 ESM embedding columns can be concatenated onto the result.
    """
    rows = [substitution_features(w, m) for w, m in zip(df["wt_aa"], df["mut_aa"])]
    X = pd.DataFrame(rows, index=df.index)
    X["log_position"] = np.log1p(df["position"].astype(float))
    # One-hot wild-type and mutant identity (20 + 20 columns).
    for aa in AA_ORDER:
        X[f"wt_{aa}"] = (df["wt_aa"] == aa).astype(float)
        X[f"mut_{aa}"] = (df["mut_aa"] == aa).astype(float)
    return X.astype(float)
