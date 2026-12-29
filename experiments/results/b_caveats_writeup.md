# Block B caveats, temporal, DMS, external predictors

## B1 Temporal validation
- A true prospective test is **not yet possible**: ClinVar `variant_summary.txt.gz`
  downloaded 2026-12-27 from NCBI FTP is byte-identical (460,328,007 B,
  sha256 7b4da8d7…fe9b2) to the frozen snapshot (release last modified
  2026-12-21). Zero new allele_ids. Re-download after a future ClinVar
  release and score newly appearing ≥2-star missense P/LP vs B/LB variants
  with the frozen-trained model; that is the only clean temporal test.
- The within-snapshot split by `LastEvaluated` (the file has no
  `DateLastEvaluated` column) is a **proxy with strong limitations**:
  LastEvaluated is the last touch, not first classification; labels and
  review status are snapshot-current values, so reclassification leakage
  runs both ways; bulk re-evaluation in 2025 to 26 means the ≤2021 train set
  (n=9,245, prevalence 0.214) is "variants nobody has touched since 2021",
  while the ≥2023 test set (n=55,124, prevalence 0.406) is recently
  curated. Selection and prevalence shift, not just time, separate them.
- Primary proxy (train ≤2021-12-31, test ≥2023-01-01): AUROC 0.875,
  AUPRC 0.838, MCC 0.493; temporal+unseen-gene (n=32,392): AUROC 0.829,
  AUPRC 0.681. Discrimination degrades modestly; **calibration collapses**
  (ECE 0.21, slope 0.43, mean predicted 0.20 vs prevalence 0.41), the
  headline temporal finding is calibration non-transport under curation
  shift, and it must not be quoted as prospective performance.
- 33/66,133 variants lack a parseable date (excluded from both sides via
  the gap); 17 alleles have duplicate GRCh38 rows (PAR X/Y), 3 with
  differing PositionVCF by chromosome copy, first row kept.

## B3 External predictors (REVEL, AlphaMissense)
- Reference comparison only, **not a fair benchmark**: REVEL was trained on
  disease/neutral sets overlapping ClinVar-era variants; AlphaMissense was
  calibrated/evaluated on ClinVar; neither score is gene-disjoint, whereas
  VariantScope scores are gene-disjoint OOF. Their higher AUROCs
  (common intersection n=63,963: REVEL 0.976, AlphaMissense 0.960,
  VariantScope 0.893) therefore cannot be read as a clean ranking, and no
  superiority/inferiority claim should be made from this table alone.
- Coverage is transcript-dependent: AlphaMissense hg38 (canonical
  transcripts) covers 64,242/66,133 (97.1%), REVEL v1.3 65,795 (99.5%),
  both 63,963 (96.7%). Uncovered variants are not random (non-canonical
  transcripts/isoforms), so coverage-restricted metrics are slightly
  optimistic for all models, including VariantScope OOF on the same subset.
- REVEL rows were matched by genomic key, preferring the transcript row
  whose ref/alt amino acids match the ClinVar protein change; where no
  amino-acid match existed the maximum score across transcripts was used
  (flagged in `b_external_scores.csv.gz`).
- Licences: AlphaMissense Zenodo record 10813168 v2 states CC BY 4.0
  (the file header still carries the older CC BY-NC-SA notice, resolve
  before any redistribution of joined scores); REVEL Zenodo 7072866 states
  ODbL, authors state free non-commercial use. dbNSFP was not used: its
  academic branch requires institutional-email registration (~50 GB);
  a supervisor/institutional registration would be needed for that route.
- Disagreement at 0.5 is substantial (VariantScope vs REVEL 19.3% of the
  common set; all three wrong on 1,086 variants), so the models are not
  interchangeable even where AUROCs look close on other subsets.

## B2 DMS / ProteinGym (zero-shot + combined complete)
- DMS fitness ≠ clinical pathogenicity. Assays measure stability, binding,
  activity, expression or growth in specific cellular contexts;
  gain-of-function pathogenic variants can score as fit. Example in these
  data: TP53 Giacomelli assays give *negative* zero-shot Spearman
  (−0.13 to −0.16) because p53 loss-of-function increases growth under
  Nutlin/etoposide selection. Per-assay results must be reported with
  assay context, never pooled into a single "pathogenicity correlation"
  without the distribution.
- `DMS_score` is harmonised so higher = higher fitness; Spearman for the
  combined pathogenicity probability is therefore expected negative,
  zero-shot LLR positive. Signs are stated in every output file.
- Zero-shot ESM2-8M LLR (all 329,664 human single mutants, 96 assays):
  median per-assay Spearman 0.185 (IQR 0.09 to 0.32) after removing
  ClinVar-overlapping variants; stability/expression assays higher
  (~0.28), organismal-fitness lower (~0.11). This is the small-model
  experimental-concordance baseline the combined model must beat on the
  identical capped sample.
- Overlap removal uses gene + canonical position + mutant AA
  (2,735 variant-rows); 22 assays needed inferred sequence offsets
  (≥0.85 identity), 16 are domain fragments (ESM context = assay
  target_seq, not full-length protein), and 2 TAPBPR assays could not be
  mapped to reviewed UniProt, so their overlap status is unknown
  (sensitivity excluding them: median rho 0.188, unchanged conclusion).
- Combined model (LightGBM trained on all 66,133 ClinVar; capped sample
  <=500 non-overlap variants/assay, seed 42, + all 2,735 overlap rows;
  47,535 rows scored, 96 assays): primary overlap-removed, paired on
  identical rows, fitness-aligned median per-assay Spearman 0.348
  (IQR 0.279-0.451) vs zero-shot same-sample 0.191 (IQR 0.090-0.337);
  paired delta median +0.127 (IQR 0.030-0.218), combined higher in
  79/96 assays, Wilcoxon p=1.1e-12. Raw rho(combined_prob, DMS_score)
  median is -0.348 (sign as expected). Overlap-included sensitivity:
  0.355 vs 0.194, delta +0.131, optimistic, because overlap rows were
  in ClinVar training; the overlap-removed number is the headline.
- The combined advantage is assay-type dependent: Activity delta
  median +0.171 (19/20 assays), OrganismalFitness +0.148 (26/30),
  Stability +0.106 (17/23), Expression +0.092 (13/15), but Binding
  +0.004 (4/8, Wilcoxon p=0.74, only 8 assays), no detectable
  combined advantage for binding assays in this sample. Gene-unseen
  assays (26) still show delta +0.109 (18/26), so the advantage is
  not only same-gene ClinVar exposure, though assay mix differs.
  Excluding the 2 unmapped TAPBPR assays leaves medians unchanged
  (0.351 vs 0.191). Only 1/96 combined aligned rhos is negative
  (TARDBP Bolognesi -0.102); where zero-shot is already strong
  (e.g. DLG4 0.695) the combined model does not always add (0.652).
- Capped sampling (<=500/assay) adds per-assay rho sampling noise;
  the paired identical-row comparison mitigates this for the
  combined-vs-zero-shot contrast, and capped zero-shot (0.191) is
  close to full-variant zero-shot (0.185). Do not pool assays into
  one correlation: scales, selections and contexts differ.
