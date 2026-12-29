# Paper experiments: reproducibility package

Scripts, aggregate metrics, split assignments and figures for the
leakage-aware evaluation study. Headline: gene-disjoint AUROC 0.8956
(SD 0.0008, 5 repeats x 5 folds) on 66,133 sequence-matched ClinVar
missense variants. Random-split AUROC is 0.946. The gap is the leakage
this study measures.

## Dataset and exclusion limitation

Filtering criteria, exactly as implemented in `../src/build_dataset.py`:
ClinVar `variant_summary.txt.gz` (snapshot last modified 21 December
2026, SHA-256 in `../data/processed/data_card.json`); Assembly GRCh38;
Type single nucleotide variant; protein change parsed from the HGVS name
as a missense substitution (wild-type and mutant amino acids differ, so
synonymous changes are excluded); ClinicalSignificance exactly
Pathogenic, Likely pathogenic or Pathogenic/Likely pathogenic (label 1)
versus Benign, Likely benign or Benign/Likely benign (label 0), which
excludes variants of uncertain significance and conflicting
classifications; review status at least 2 gold stars; one row per gene
plus protein change, with gene and protein changes carrying conflicting
labels dropped (none were found). Note: the code does not filter on a
separate germline origin column. Germline interpretation comes from the
ClinicalSignificance classification field itself.

This gave 67,382 variants (25,726 pathogenic, 41,656 benign) in 7,510
genes. Phase 2 then required the stated wild-type residue to match a
UniProt reviewed human canonical or isoform sequence. 66,133 variants
(98.15%, 7,422 genes) matched and were modelled. The 1,249 unmatched
variants (1.85%) were excluded, mostly because of transcript numbering
differences. The excluded variants showed a different class
distribution: 15.1% pathogenic among the excluded variants versus 38.6%
pathogenic among the matched variants. Phase-2 and paper estimates
therefore apply to the sequence-matched population and may not
generalise equally to unmatched variants. Counts and label balances are
in `../data/processed/data_card.json` and
`../data/processed/esm_mapping_report.json`.

## Result map

| Result | Script | Output |
|---|---|---|
| Repeated gene-disjoint CV, 5x5, AUROC 0.8956 | `scripts/a1_repeated_cv.py` | `results/blockA/a1_repeated_cv.json`, `a1_repeated_cv_metrics.csv`, `a1_repeat1_bootstrap.json` |
| Within-gene performance | `scripts/a2_within_gene.py` | `results/blockA/a2_within_gene.csv`, `a2_within_gene.json` |
| Identical-split baselines incl. gene null | `scripts/a3_baselines.py` | `results/blockA/a3_baselines.csv`, `a3_baselines.json` |
| Harder splits (position, chromosome, embedding-cluster) | `scripts/a4_harder_splits.py` | `results/blockA/a4_harder_splits.csv`, `a4_harder_splits.json`, `a4_gene_clusters.csv` |
| Calibration (A5) | `scripts/a5_calibration.py` | `results/blockA/a5_calibration.json`, `a5_calibration_per_seed.csv`, `a5_reliability.csv`, `a5_prevalence_shift.csv`, `a5_abstention.csv` |
| Nested calibration (A7) | `scripts/a7_nested_calibration.py` | `results/blockA/a7_nested_calibration.json`, `a7_nested_calibration_per_fold.csv` |
| Error analysis | `scripts/a6_error_analysis.py` | `results/blockA/a6_error_analysis.csv`, `a6_error_analysis.json`, `a6_gene_brier_ge25.csv` |
| Temporal proxy validation | `scripts/b_temporal.py` | `results/b_temporal_metrics.json`, `b_temporal_metrics.csv`, `splits/b_temporal_split_allele_ids.csv.gz` |
| ProteinGym DMS check | `scripts/b_dms_prep.py`, `b_dms_zeroshot.py`, `b_dms_embed_score.py` | `results/b_dms_combined_summary.json`, `b_dms_combined_per_assay.csv`, `b_dms_zeroshot_summary.json`, `b_dms_assays.csv` |
| External predictor reference (aggregates only) | `scripts/b_external.py` | `results/b_external_metrics.json`, `b_external_metrics.csv` |
| ESM2 scaling 8M to 650M | `scripts/c_esm_scaling.py` | `results/c_scaling_results_8k.json`, `c_scaling_results_full.json`, `c_scaling_summary.md`, `c_efficiency.md` |
| Figures 1 to 5 | `scripts/make_figures.py` | `figures/fig1` to `fig5` (PNG and PDF) |

Calibration headline, stated honestly: Platt scaling fitted on
calibration genes and tested on disjoint genes gave a per-seed mean ECE
of 0.0156 (SD 0.0059) across 5 seeds. The pooled ECE across seeds was
0.0056. Pooling cancels bin errors and test variants can recur across
seeds, so the per-seed mean is the better single-split estimate. Nested gene-disjoint calibration (outer 5 folds untouched, Platt and isotonic fitted on inner out-of-fold predictions within outer-train genes only): uncalibrated ECE per-fold mean 0.0323 (SD 0.0077), Platt 0.0159 (SD 0.0038), isotonic 0.0161 (SD 0.0040); pooled Platt ECE 0.0121, gene-cluster bootstrap 95% CI [0.0063, 0.0255]; Brier 0.1286 to 0.1273 (Platt). ECE difference Platt minus uncalibrated pooled -0.0182, 95% CI [-0.0344, +0.0023], so the improvement is consistent across folds but not a clean significant win by gene-cluster bootstrap. Nested per-fold Platt ECE matches A5 per-seed mean, confirming A5 was not inflated. The shipped demo Platt calibrator is fitted on gene-disjoint out-of-fold predictions for deployment; that fit is not an independent calibration estimate.

Split assignments are in `splits/fold_assignments.csv.gz`: allele ID and
gene for all 66,133 modelled variants, A1 fold for each of 5 repeats,
A3 random fold, A4 position-disjoint and embedding-cluster-disjoint
folds, and A5 part per seed (0 train, 1 calibration, 2 test).

## How to rerun

From the repository root:

```bash
pip install -r requirements.txt
python src/build_dataset.py      # ClinVar download and filtering
python src/esm_features.py       # UniProt mapping and ESM2-8M embeddings
python experiments/scripts/a1_repeated_cv.py
python experiments/scripts/a3_baselines.py
python experiments/scripts/a4_harder_splits.py
python experiments/scripts/a5_calibration.py
python experiments/scripts/a2_within_gene.py   # uses A1 out-of-fold cache
python experiments/scripts/a6_error_analysis.py
python experiments/scripts/make_figures.py
```

Block B and C scripts need the downloads below placed under
`experiments/data/` (gitignored). Scripts resolve paths relative to
this folder and the repository root, so run them from a full checkout.
Out-of-fold caches, embeddings and model files are regenerated locally
and are not tracked. Reruns overwrite the aggregate files in
`experiments/results/`.

## Downloads and licences

- ClinVar: NCBI public data. Raw file not redistributed here; the
  processed labelled dataset is in `../data/processed/`.
- UniProt reviewed human proteome: CC BY 4.0. Downloaded by
  `src/esm_features.py`, not tracked.
- ESM2 ONNX exports (Xenova conversions of facebook/esm2 models,
  upstream MIT): pinned revisions are recorded in
  `scripts/c_esm_scaling.py`. Model files are large and gitignored;
  `c_esm_scaling.py download <size>` refetches them.
- ProteinGym v1.3 DMS substitutions: MIT licence for the collection,
  with citation of the original assay papers required. Raw assay files
  and per-variant DMS score files are not redistributed here; only
  per-assay aggregate correlations are included. Download from
  https://marks.hms.harvard.edu/proteingym/ProteinGym_v1.3/DMS_ProteinGym_substitutions.zip
  into `experiments/data/proteingym/`.
- AlphaMissense hg38 scores (Zenodo 10.5281/zenodo.10813168): the record
  states CC BY 4.0, but the file header carries an older CC BY-NC-SA
  notice. Because of that conflict, no AlphaMissense score file and no
  per-variant joined scores are redistributed here. Only aggregate
  metrics are included. Download it yourself into
  `experiments/data/alphamissense/` to rerun `b_external.py`.
- REVEL v1.3 (Zenodo 10.5281/zenodo.7072866): ODbL, with the authors
  stating free non-commercial use. No REVEL score file and no
  per-variant joined scores are redistributed here. Only aggregate
  metrics are included. Download it yourself into
  `experiments/data/revel/` to rerun `b_external.py`.
- Temporal check: place a current ClinVar `variant_summary.txt.gz` in
  `experiments/data/clinvar_current/`. The December 2026 download was
  byte-identical to the frozen snapshot, so no prospective test was
  possible then.

## What is deliberately not in git

Raw ClinVar, AlphaMissense, REVEL and ProteinGym downloads; per-variant
external score joins (`b_external_scores.csv.gz`); per-variant DMS score
files; embedding arrays (`.npz`, tens to hundreds of MB, regenerated by
the scripts); ONNX model files; out-of-fold prediction caches; trained
LightGBM model text files. Aggregate metrics, split assignments,
scripts and figures are included so every headline number can be
checked and regenerated.
