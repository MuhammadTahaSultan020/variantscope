# VariantScope: Leakage-Aware Prediction of Missense Variant Pathogenicity

**Muhammad Taha Sultan** · BS Bioinformatics, Quaid-i-Azam University, Islamabad
[Website](https://muhammadtahasultan020.github.io/) · [GitHub](https://github.com/MuhammadTahaSultan020) · [ORCID](https://orcid.org/0009-0004-8849-6334)

[![CI](https://github.com/MuhammadTahaSultan020/variantscope/actions/workflows/ci.yml/badge.svg)](https://github.com/MuhammadTahaSultan020/variantscope/actions/workflows/ci.yml)

**Live demo:** https://muhammadtahasultan020.github.io/variantscope.html, ESM2 + LightGBM inference running entirely in your browser (ONNX Runtime Web); no variant data leaves the page.


VariantScope predicts whether a missense variant is pathogenic or benign, and,
just as importantly, measures how much of that prediction is real signal
versus **gene-identity leakage**. Most published evaluations split variants
randomly, so the same gene appears in both training and test data. Because
ClinVar is ascertained gene by gene, simply knowing which gene a variant sits
in is highly predictive. This project quantifies that effect directly.

> **Research tool only.** VariantScope is a research and education project.
> Its predictions must not be used for clinical decisions.

## Key findings

**Phase 2 (ESM2 embeddings):** adding protein language model context raises
honest gene-disjoint AUROC from **0.768 to 0.896** (phase-1 features on the same 66,133-variant subset; 0.757 on the full 67,382, combined LightGBM), with
chromosome hold-out at 0.893, while the random-split number inflates to
0.946. The gap between those numbers is the leakage this project measures.

**Phase 1 (leakage null):**

A null model that knows **nothing about the variant**, only the pathogenic
fraction of its gene in the training data, reaches **AUROC 0.916** under a
random split, better than every real model below. Under gene-disjoint
evaluation (test genes never seen in training) it collapses to **0.487**,
that is, chance. The 0.43 AUROC gap is pure leakage. The real models, which use
only amino-acid change properties, barely move between the two evaluations,
their performance is honest, if modest. Phase 2 shows the same leakage
pattern returns through sequence embeddings themselves: a mean window
embedding is partly a protein fingerprint, so random-split AUROC jumps to
0.945 to 0.946, while gene-disjoint evaluation gives the defensible 0.891 to 0.896.

## Dataset

- Source: [ClinVar](https://www.ncbi.nlm.nih.gov/clinvar/) `variant_summary.txt.gz`,
  release last modified **21 December 2026**, pinned by SHA-256
  (`7b4da8d7…fe9b2`, full hash in `data/processed/data_card.json` and
  `PROVENANCE.md`); the build script warns if a rerun downloads a newer release
- Filters: GRCh38, single-nucleotide missense variants, aggregate
  germline classification Pathogenic/Likely pathogenic vs Benign/Likely
  benign (ClinicalSignificance field), review status
  **≥ 2 gold stars**, one row per gene + protein change, VUS/conflicting excluded
- **67,382 variants** (25,726 pathogenic, 41,656 benign) across **7,510 genes**

Exact criteria as implemented in `src/build_dataset.py`: Assembly
GRCh38; Type single nucleotide variant; missense protein change parsed
from the HGVS name with wild-type and mutant amino acids different;
ClinicalSignificance exactly Pathogenic, Likely pathogenic or
Pathogenic/Likely pathogenic versus Benign, Likely benign or
Benign/Likely benign, which excludes variants of uncertain significance
and conflicting classifications; review status at least 2 gold stars;
one row per gene plus protein change. ClinicalSignificance in
variant_summary is ClinVar's aggregate germline classification, with
somatic clinical impact and oncogenicity in separate columns, but the
code does not filter on the separate OriginSimple field, so germline
origin was not independently filtered. Origin audit of the frozen
snapshot (experiments/scripts/a8_origin_sensitivity.py): of 66,133
WT-validated variants, 65,445 (98.96%) are OriginSimple germline, 656
(0.99%) germline/somatic, 12 (0.02%) somatic and 20 (0.03%) unknown;
the mixed, somatic and unknown rows are 86 to 100% pathogenic.
Re-scoring the repeated gene-disjoint out-of-fold predictions on the
germline-only subset gives AUROC 0.8958 and AUPRC 0.8479, versus
0.8956 and 0.8497 on the full set, so the headline does not depend on
mixed-origin rows. That sensitivity analysis re-scores existing
predictions and does not remove mixed-origin rows from training; a
manuscript dataset should either apply an explicit OriginSimple filter
or describe the set as above.

## Features (phase 1)

Computed from the amino-acid substitution alone (56 features): BLOSUM62
score, Grantham distance, physicochemical deltas (hydrophobicity, volume,
charge, polarity), special-residue flags (Gly/Pro/Cys), log position, and
wild-type/mutant one-hot identity. Predictor scores such as REVEL or
AlphaMissense are deliberately **not** used as features, because they were
trained/calibrated on ClinVar-like labels and would make evaluation circular.

## Features (phase 2)

Variants were mapped to UniProt reviewed human canonical/isoform sequences
(release **2026_04**, downloaded 25 December 2026; verified 26 December 2026
that a fresh 2026_04 download reproduces the exact entry counts and every
committed wild-type residue) and the wild-type residue at each stated
position was validated: **66,133 / 67,382 variants (98.15%)** matched
(62,756 canonical primary, 209 alias, 3,168 isoform); the remaining 1,249
(1.85%, mostly transcript-numbering differences) are excluded from phase-2
modelling and reported in `data/processed/esm_mapping_report.json`, never
forced. Phase-2 ablation uses the same 66,133 rows for every feature set.

ESM2-8M (`esm2_t6_8M_UR50D`, 320-d embeddings; Xenova ONNX export pinned to
revision `361983e` with SHA-256 verification, never `main`, see
`PROVENANCE.md`) was run via ONNX Runtime
(int8-quantized export; measured 34 vs 17 sequences/s vs FP32 on CPU,
hidden-state correlation 0.997). From a ±100 aa window per variant:
mutant-minus-wild-type hidden-state delta at the mutated position (320),
mean wild-type window embedding (320), and the WT-marginal zero-shot
log-odds log P(mutant) − log P(wild type) (1). Embeddings (105 MB) are
generated by `src/esm_features.py` and not tracked in git.

## Results

5-fold cross-validation, out-of-fold predictions. Random split =
stratified K-fold; gene-disjoint = GroupKFold grouped by gene (headline).

| Model | AUROC random | AUROC gene-disjoint | AUPRC gene-disjoint | MCC gene-disjoint |
|---|---|---|---|---|
| **LightGBM** | 0.7679 | **0.7571** | 0.6537 | 0.3742 |
| Logistic regression | 0.7492 | 0.7474 | 0.6250 | 0.3575 |
| Random forest | 0.7084 | 0.7003 | 0.5806 | 0.2873 |
| Gene-identity null | 0.9160 | 0.4868 | 0.3739 | 0.0000 |

On the cancer-gene subset (19 genes incl. TP53, BRCA1/2, PTEN, KRAS;
2,418 variants), gene-disjoint LightGBM gives AUROC 0.7265, AUPRC 0.8320.

![ROC and precision-recall curves](results/roc_pr_curves.png)

![Calibration](results/calibration.png)

![Feature importance](results/feature_importance.png)

Full metrics: [`results/metrics.json`](results/metrics.json).

## Results (phase 2 ablation)

Same 66,133 WT-validated variants for every row. LightGBM settings are
identical across feature sets (500 trees, per-tree feature subsampling 0.25).

| Features + model | AUROC random | AUROC gene-disjoint | AUROC chromosome hold-out | AUPRC gene-disjoint | MCC gene-disjoint |
|---|---|---|---|---|---|
| A. Phase-1 only + LightGBM | 0.7751 | 0.7681 | 0.7682 | 0.6733 | 0.3865 |
| A. Phase-1 only + MLP | 0.7674 | 0.7651 | 0.7674 | 0.6686 | 0.3737 |
| B. ESM only + LightGBM | 0.9447 | 0.8913 | 0.8879 | 0.8434 | 0.5940 |
| B. ESM only + MLP | 0.9146 | 0.8511 | 0.8568 | 0.7964 | 0.5408 |
| **C. Combined + LightGBM** | **0.9463** | **0.8960** | **0.8926** | **0.8496** | **0.6061** |
| C. Combined + MLP | 0.9148 | 0.8613 | 0.8624 | 0.8078 | 0.5513 |

The ESM2-8M zero-shot WT log-odds alone gives AUROC 0.6443, the smallest
ESM2 model is a weak zero-shot scorer; the supervised embedding features
carry the signal. On the cancer-gene subset (19 genes, 2,418 variants),
combined LightGBM gene-disjoint AUROC is **0.9074** (AUPRC 0.9475).

Note the leakage gap grows with embedding features (0.946 random vs 0.896
gene-disjoint): sequence context genuinely helps (+0.128 AUROC honestly),
and simultaneously gives the model a protein fingerprint to memorise under
random splits. Both effects are real; only the gene-disjoint number should
be quoted as expected performance on unseen genes.

![Phase 2 ROC and precision-recall](results/roc_pr_phase2.png)

![Phase 2 calibration](results/calibration_phase2.png)

Full metrics: [`results/metrics_phase2.json`](results/metrics_phase2.json).

## Reproduce

```bash
pip install -r requirements.txt        # or: conda env create -f environment.yml
python src/build_dataset.py            # downloads ClinVar, builds dataset
python src/train_evaluate.py           # phase 1 models + figures
python src/esm_features.py             # UniProt mapping + ESM2 embeddings
python src/train_phase2.py             # phase 2 ablation + figures
python src/export_demo.py              # demo classifier ONNX + calibration
```

The processed datasets are included (`data/processed/`, ~2.6 MB for both CSVs) and are the exact snapshot behind the reported metrics; rerunning the download scripts fetches the latest ClinVar/UniProt releases, so numbers may drift, the scripts warn when downloads differ from the pinned snapshot in `PROVENANCE.md`. The raw
460 MB ClinVar file is downloaded by the script and not tracked in git.
Embedding chunks are cache-fingerprinted (model revision + exact window
sequences), so a changed UniProt release or remapping invalidates stale
embeddings instead of silently reusing them. Unit tests
(`python -m pytest tests/ -q`) cover the feature builder, cache
invalidation and the pinned revisions; CI also checks the committed
data counts against this README.

## Repository structure

```
src/build_dataset.py    ClinVar download + filtering + data card
src/features.py         amino-acid change features
src/train_evaluate.py   phase 1 models, random vs gene-disjoint CV, figures
src/esm_features.py     UniProt WT validation + ESM2-8M ONNX embeddings
src/train_phase2.py     phase 2 ablation (phase1 / ESM / combined), figures
src/export_demo.py      exports demo classifier ONNX + calibration
demo/                   classifier.onnx (committed, checksum in demo/README.md) + calibration.json
tests/                  unit tests (features, cache invalidation, pins)
PROVENANCE.md           pinned ClinVar/UniProt/model revisions + checksums
data/                   processed datasets + reports (see data/README.md)
results/                metrics (phase 1 + 2), ROC/PR, calibration, importance
experiments/            paper evaluation scripts, aggregate metrics, splits, figures
```

Paper experiments (repeated gene-disjoint CV, baselines, harder
splits, calibration, temporal proxy, ProteinGym DMS, external
reference aggregates, ESM2 scaling) are in
[`experiments/`](experiments/README.md), with a result-to-script map,
rerun steps, download sources and licences. Licence-restricted raw
score files and large embeddings or models are not redistributed;
aggregate metrics and split assignments are included.

## Limitations

- ESM2-8M is the smallest ESM2 model; larger models (35M to 650M) and
  masked-marginal scoring would likely improve both zero-shot and embedding
  features. Embeddings use the int8-quantized ONNX export (validated
  against FP32, hidden-state correlation 0.997).
- ClinVar labels carry ascertainment bias and occasional errors; the ≥2★
  filter reduces but does not remove this.
- 1,249 of 67,382 variants (1.85%) could not be WT-validated against
  UniProt canonical or isoform sequences (mostly transcript numbering
  differences) and are excluded from phase 2, leaving 66,133 modelled
  variants. The excluded variants showed a different class
  distribution: 15.1% pathogenic among excluded variants versus 38.6%
  pathogenic among matched variants. Phase-2 estimates therefore apply
  to the sequence-matched population and may not generalise equally to
  unmatched variants.
- Not comparable head-to-head with AlphaMissense/REVEL headline numbers,
  which use different test sets and evaluation designs, that difference is
  part of the point of this project.

## References

- Landrum MJ et al. ClinVar. *Nucleic Acids Res* 2018. https://www.ncbi.nlm.nih.gov/clinvar/
- Grimm DG et al. The evaluation of tools used to predict the impact of
  missense variants is hindered by two types of circularity. *Hum Mutat* 2015.
- Henikoff S, Henikoff JG. Amino acid substitution matrices from protein
  blocks. *PNAS* 1992 (BLOSUM62).
- Grantham R. Amino acid difference formula to help explain protein
  evolution. *Science* 1974.
- Cheng J et al. Accurate proteome-wide missense variant effect prediction
  with AlphaMissense. *Science* 2023.
- Lin Z et al. Evolutionary-scale prediction of atomic-level protein
  structure with a language model (ESM2). *Science* 2023.
- Meier J et al. Language models enable zero-shot prediction of the
  effects of mutations on protein function. *NeurIPS* 2021.
- UniProt Consortium. UniProt: the Universal Protein Knowledgebase.
  https://www.uniprot.org/ (reviewed human proteome, accessed Dec 2026).

## License

MIT, see [LICENSE](LICENSE).
