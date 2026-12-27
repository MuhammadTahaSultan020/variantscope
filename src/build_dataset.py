"""Build the VariantScope labeled missense dataset from ClinVar.

Downloads ClinVar's variant_summary.txt.gz (if not already present), then
filters to GRCh38 single-nucleotide missense variants with a clear
pathogenic/likely-pathogenic vs benign/likely-benign germline
classification and review status of at least 2 gold stars.

Usage:
    python src/build_dataset.py [--raw-dir data/raw] [--out data/processed]
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import re
import urllib.request
from pathlib import Path

import pandas as pd

CLINVAR_URL = (
    "https://ftp.ncbi.nlm.nih.gov/pub/clinvar/tab_delimited/"
    "variant_summary.txt.gz"
)
# Committed snapshot behind the reported metrics: variant_summary.txt.gz
# last modified 21 December 2026. ClinVar does not keep old releases at
# this URL, so the SHA-256 is the pin: a rerun that downloads a newer
# release warns loudly and the committed processed CSV remains canonical.
CLINVAR_SNAPSHOT_DATE = "2026-12-21"
CLINVAR_SNAPSHOT_SHA256 = (
    "7b4da8d74cd17ae08ea0d03d145b98116afdb540c48df309022e7392c58fe9b2")

# Review-status strings mapped to ClinVar gold-star tiers.
REVIEW_STARS = {
    "practice guideline": 4,
    "reviewed by expert panel": 3,
    "criteria provided, multiple submitters, no conflicts": 2,
    "criteria provided, single submitter": 1,
    "criteria provided, conflicting classifications": 1,
    "no assertion criteria provided": 0,
    "no classification provided": 0,
    "no classification for the individual variant": 0,
}

PATHOGENIC = {"Pathogenic", "Likely pathogenic", "Pathogenic/Likely pathogenic"}
BENIGN = {"Benign", "Likely benign", "Benign/Likely benign"}

# p.Arg248Gln style protein change at the end of the HGVS name.
PROTEIN_CHANGE = re.compile(r"\(p\.([A-Z][a-z]{2})(\d+)([A-Z][a-z]{2})\)\s*$")

AA3_TO_1 = {
    "Ala": "A", "Arg": "R", "Asn": "N", "Asp": "D", "Cys": "C",
    "Gln": "Q", "Glu": "E", "Gly": "G", "His": "H", "Ile": "I",
    "Leu": "L", "Lys": "K", "Met": "M", "Phe": "F", "Pro": "P",
    "Ser": "S", "Thr": "T", "Trp": "W", "Tyr": "Y", "Val": "V",
}

USECOLS = [
    "#AlleleID", "Type", "Name", "GeneSymbol", "ClinicalSignificance",
    "Assembly", "Chromosome", "Start", "ReferenceAllele", "AlternateAllele",
    "ReviewStatus",
]


def download_clinvar(raw_dir: Path) -> Path:
    raw_dir.mkdir(parents=True, exist_ok=True)
    dest = raw_dir / "variant_summary.txt.gz"
    if dest.exists():
        print(f"Using existing {dest} ({dest.stat().st_size / 1e6:.0f} MB)")
        return dest
    print(f"Downloading {CLINVAR_URL} ...")
    urllib.request.urlretrieve(CLINVAR_URL, dest)
    print(f"Downloaded {dest.stat().st_size / 1e6:.0f} MB")
    return dest


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build(raw_path: Path, min_stars: int = 2) -> tuple[pd.DataFrame, dict]:
    stats: dict = {"rows_total": 0}
    kept = []
    with gzip.open(raw_path, "rt") as fh:
        reader = pd.read_csv(
            fh, sep="\t", usecols=USECOLS, dtype=str, chunksize=200_000,
            low_memory=False,
        )
        for chunk in reader:
            stats["rows_total"] += len(chunk)
            df = chunk[
                (chunk["Assembly"] == "GRCh38")
                & (chunk["Type"] == "single nucleotide variant")
            ].copy()
            df["label"] = df["ClinicalSignificance"].map(
                lambda s: 1 if s in PATHOGENIC else (0 if s in BENIGN else -1)
            )
            df = df[df["label"] >= 0]
            df["review_stars"] = df["ReviewStatus"].map(REVIEW_STARS).fillna(0)
            df = df[df["review_stars"] >= min_stars]
            parsed = df["Name"].str.extract(PROTEIN_CHANGE)
            df["wt_aa3"], df["position"], df["mut_aa3"] = (
                parsed[0], parsed[1], parsed[2],
            )
            df = df.dropna(subset=["wt_aa3", "mut_aa3"])
            df = df[df["wt_aa3"] != df["mut_aa3"]]  # exclude synonymous
            kept.append(df)

    df = pd.concat(kept, ignore_index=True)
    df["wt_aa"] = df["wt_aa3"].map(AA3_TO_1)
    df["mut_aa"] = df["mut_aa3"].map(AA3_TO_1)
    df = df.dropna(subset=["wt_aa", "mut_aa"])
    df["position"] = df["position"].astype(int)
    df["label"] = df["label"].astype(int)

    out = pd.DataFrame({
        "allele_id": df["#AlleleID"],
        "gene": df["GeneSymbol"],
        "chrom": df["Chromosome"],
        "pos_grch38": df["Start"],
        "ref": df["ReferenceAllele"],
        "alt": df["AlternateAllele"],
        "protein_change": "p." + df["wt_aa3"] + df["position"].astype(str)
        + df["mut_aa3"],
        "wt_aa": df["wt_aa"],
        "position": df["position"],
        "mut_aa": df["mut_aa"],
        "clinical_significance": df["ClinicalSignificance"],
        "review_status": df["ReviewStatus"],
        "review_stars": df["review_stars"].astype(int),
        "label": df["label"],
    })

    # Same gene + protein change can appear via multiple transcripts/alleles.
    # Keep one row per gene/protein-change; drop changes with conflicting
    # labels across records (label noise we cannot resolve).
    grouped = out.groupby(["gene", "protein_change"])["label"].nunique()
    conflicting = grouped[grouped > 1].index
    stats["conflicting_gene_protein_changes_dropped"] = int(len(conflicting))
    out = out[~out.set_index(["gene", "protein_change"]).index.isin(conflicting)]
    before = len(out)
    out = out.drop_duplicates(subset=["gene", "protein_change"], keep="first")
    stats["duplicate_rows_dropped"] = int(before - len(out))
    out = out.sort_values(["gene", "position"]).reset_index(drop=True)

    stats.update({
        "min_review_stars": min_stars,
        "variants": int(len(out)),
        "pathogenic": int((out["label"] == 1).sum()),
        "benign": int((out["label"] == 0).sum()),
        "genes": int(out["gene"].nunique()),
        "review_star_counts": {
            str(k): int(v)
            for k, v in out["review_stars"].value_counts().sort_index().items()
        },
        "top_genes": out["gene"].value_counts().head(15).to_dict(),
    })
    return out, stats


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", default="data/raw")
    ap.add_argument("--out", default="data/processed")
    ap.add_argument("--min-stars", type=int, default=2)
    args = ap.parse_args()

    raw_path = download_clinvar(Path(args.raw_dir))
    df, stats = build(raw_path, min_stars=args.min_stars)
    stats["source_url"] = CLINVAR_URL
    stats["source_sha256"] = sha256(raw_path)
    stats["snapshot_date_pinned"] = CLINVAR_SNAPSHOT_DATE
    stats["matches_pinned_snapshot"] = (
        stats["source_sha256"] == CLINVAR_SNAPSHOT_SHA256)
    if not stats["matches_pinned_snapshot"]:
        print("WARNING: downloaded ClinVar file does not match the pinned "
              f"{CLINVAR_SNAPSHOT_DATE} snapshot SHA-256 "
              f"({CLINVAR_SNAPSHOT_SHA256}); this is a newer release and "
              "counts/metrics may drift from the README.")

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / "clinvar_missense_labeled.csv.gz", index=False)
    with open(out_dir / "data_card.json", "w") as fh:
        json.dump(stats, fh, indent=2)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
