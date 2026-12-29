"""ClinVar origin audit and germline-only sensitivity analysis.

Joins the frozen ClinVar variant_summary OriginSimple field to the
67,382 filtered and 66,133 WT-validated datasets by AlleleID (GRCh38),
reports origin counts, and re-scores the existing repeated gene-disjoint
out-of-fold predictions on the germline-only subset. This is an
evaluation subset sensitivity analysis: models were trained on the full
dataset, so it does not remove mixed-origin rows from training.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "repo/data/raw/variant_summary.txt.gz"
PROCESSED = ROOT / "repo/data/processed"
OOF = ROOT / "paper/results/blockA/a1_oof_all_repeats.npz"
OUT = ROOT / "paper/results/blockA/a8_origin_sensitivity.json"


def auroc(y: np.ndarray, p: np.ndarray) -> float:
    n1 = int(y.sum())
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    ranks = pd.Series(p).rank(method="average").to_numpy()
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def auprc(y: np.ndarray, p: np.ndarray) -> float:
    if y.sum() == 0:
        return float("nan")
    order = np.argsort(-p)
    yy = y[order]
    tp = np.cumsum(yy)
    fp = np.cumsum(1 - yy)
    precision = tp / (tp + fp)
    recall = tp / y.sum()
    return float(np.sum(np.diff(np.r_[0, recall]) * precision))


def origin_table(df: pd.DataFrame, raw: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    merged = df.merge(raw, left_on="allele_id", right_on="#AlleleID", how="left")
    merged = merged.drop_duplicates("allele_id")
    table = {}
    for origin, group in merged.groupby("OriginSimple", dropna=False):
        table[str(origin)] = {
            "n": int(len(group)),
            "pct": float(100 * len(group) / len(merged)),
            "pathogenic": int(group["label"].sum()),
            "pathogenic_rate": float(group["label"].mean()),
            "genes": int(group["gene"].nunique()),
        }
    return merged, table


def score(mask: np.ndarray, y: np.ndarray, z) -> dict:
    yy = y[mask]
    out = {"n": int(mask.sum()), "pathogenic": int(yy.sum()),
           "prevalence": float(yy.mean())}
    for metric, fn in [("auroc", auroc), ("auprc", auprc)]:
        values = [fn(yy, z[f"prob_repeat{i}"][mask]) for i in range(1, 6)]
        out[metric + "_per_repeat"] = [float(v) for v in values]
        out[metric + "_mean"] = float(np.nanmean(values))
        out[metric + "_sd"] = float(np.nanstd(values, ddof=1))
    brier = [float(np.mean((z[f"prob_repeat{i}"][mask] - yy) ** 2))
             for i in range(1, 6)]
    out["brier_per_repeat"] = brier
    out["brier_mean"] = float(np.mean(brier))
    out["brier_sd"] = float(np.std(brier, ddof=1))
    return out


def main() -> None:
    labeled = pd.read_csv(PROCESSED / "clinvar_missense_labeled.csv.gz",
                          dtype={"allele_id": str})
    mapped = pd.read_csv(PROCESSED / "variants_mapped.csv.gz",
                         dtype={"allele_id": str})
    ids = set(labeled["allele_id"])
    chunks = []
    for chunk in pd.read_csv(
        RAW, sep="\t",
        usecols=["#AlleleID", "Assembly", "Origin", "OriginSimple",
                 "Oncogenicity", "SomaticClinicalImpact"],
        dtype=str, chunksize=100_000, low_memory=False,
    ):
        keep = chunk[(chunk["Assembly"] == "GRCh38")
                     & chunk["#AlleleID"].isin(ids)]
        if len(keep):
            chunks.append(keep)
    raw = pd.concat(chunks, ignore_index=True)

    _, table_67382 = origin_table(labeled, raw)
    merged, table_66133 = origin_table(mapped, raw)

    z = np.load(OOF)
    merged["allele_id"] = merged["allele_id"].astype(int)
    merged = merged.set_index("allele_id").loc[z["allele_id"]].reset_index()
    assert (merged["label"].to_numpy() == z["y"]).all()
    y = z["y"]
    groups = {
        "all": np.ones(len(merged), dtype=bool),
        "germline_only": (merged["OriginSimple"] == "germline").to_numpy(),
        "germline_or_mixed": merged["OriginSimple"].isin(
            ["germline", "germline/somatic"]).to_numpy(),
        "germline_somatic_mixed": (
            merged["OriginSimple"] == "germline/somatic").to_numpy(),
        "somatic_or_unknown": merged["OriginSimple"].isin(
            ["somatic", "unknown"]).to_numpy(),
    }
    result = {
        "method": (
            "OriginSimple from frozen ClinVar variant_summary joined by "
            "AlleleID on GRCh38 rows; 17 pseudoautosomal duplicate rows "
            "deduplicated by AlleleID. Sensitivity re-scores existing "
            "repeated gene-disjoint OOF predictions; training still "
            "included mixed-origin rows."
        ),
        "origin_counts_67382": table_67382,
        "origin_counts_66133": table_66133,
        "sensitivity_66133": {k: score(v, y, z) for k, v in groups.items()},
    }
    OUT.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
