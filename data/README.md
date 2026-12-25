# Data

Labels come from [ClinVar](https://www.ncbi.nlm.nih.gov/clinvar/) (NCBI),
`variant_summary.txt.gz`, release last modified **21 December 2026**
(SHA-256 recorded in `processed/data_card.json`).

`src/build_dataset.py` downloads the raw file into `data/raw/` (not tracked
in git, ~460 MB) and writes the processed dataset to
`data/processed/clinvar_missense_labeled.csv.gz` (included in this repo,
~1.2 MB) plus `data/processed/data_card.json` with exact counts and filters.

Filters: GRCh38, single-nucleotide variants, missense protein change parsed
from HGVS, germline classification Pathogenic/Likely pathogenic vs
Benign/Likely benign, review status at least 2 gold stars, one row per
gene + protein change. VUS and conflicting classifications are excluded.
