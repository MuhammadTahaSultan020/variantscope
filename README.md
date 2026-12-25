# VariantScope — Leakage-Aware Prediction of Missense Variant Pathogenicity

**Muhammad Taha Sultan** · BS Bioinformatics, Quaid-i-Azam University, Islamabad
[Website](https://muhammadtahasultan020.github.io/) · [GitHub](https://github.com/MuhammadTahaSultan020) · [ORCID](https://orcid.org/0009-0004-8849-6334)

VariantScope predicts whether a missense variant is pathogenic or benign, and —
just as importantly — measures how much of that prediction is real signal
versus **gene-identity leakage**. Most published evaluations split variants
randomly, so the same gene appears in both training and test data. Because
ClinVar is ascertained gene by gene, simply knowing which gene a variant sits
in is highly predictive. This project quantifies that effect directly.

> **Research tool only.** VariantScope is a research and education project.
> Its predictions must not be used for clinical decisions.

## Key finding (phase 1)

A null model that knows **nothing about the variant** — only the pathogenic
fraction of its gene in the training data — reaches **AUROC 0.916** under a
random split, better than every real model below. Under gene-disjoint
evaluation (test genes never seen in training) it collapses to **0.487**,
i.e. chance. The 0.43 AUROC gap is pure leakage. The real models, which use
only amino-acid change properties, barely move between the two evaluations —
their performance is honest, if modest, and phase 2 (protein language model
embeddings) aims to raise it.

## Dataset

- Source: [ClinVar](https://www.ncbi.nlm.nih.gov/clinvar/) `variant_summary.txt.gz`,
  release last modified **21 December 2026** (SHA-256 in `data/processed/data_card.json`)
- Filters: GRCh38, single-nucleotide missense variants, germline
  Pathogenic/Likely pathogenic vs Benign/Likely benign, review status
  **≥ 2 gold stars**, one row per gene + protein change, VUS/conflicting excluded
- **67,382 variants** (25,726 pathogenic, 41,656 benign) across **7,510 genes**

## Features (phase 1)

Computed from the amino-acid substitution alone (56 features): BLOSUM62
score, Grantham distance, physicochemical deltas (hydrophobicity, volume,
charge, polarity), special-residue flags (Gly/Pro/Cys), log position, and
wild-type/mutant one-hot identity. Predictor scores such as REVEL or
AlphaMissense are deliberately **not** used as features, because they were
trained/calibrated on ClinVar-like labels and would make evaluation circular.

Phase 2 will add ESM2 protein language model embeddings and zero-shot
log-odds, gnomAD allele frequency (with ablation), and AlphaFold pLDDT.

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

## Reproduce

```bash
pip install -r requirements.txt        # or: conda env create -f environment.yml
python src/build_dataset.py            # downloads ClinVar, builds dataset
python src/train_evaluate.py           # trains models, writes results/
```

The processed dataset is included (`data/processed/`, ~1.2 MB); the raw
460 MB ClinVar file is downloaded by the script and not tracked in git.

## Repository structure

```
src/build_dataset.py    ClinVar download + filtering + data card
src/features.py         amino-acid change features (phase 2 ESM slots in here)
src/train_evaluate.py   models, random vs gene-disjoint CV, figures
data/                   processed dataset + data card (see data/README.md)
results/                metrics.json, ROC/PR, calibration, feature importance
```

## Limitations

- Phase-1 features describe the substitution, not its sequence/structural
  context, so performance is a floor, not a ceiling.
- ClinVar labels carry ascertainment bias and occasional errors; the ≥2★
  filter reduces but does not remove this.
- Protein positions come from ClinVar HGVS on the reported transcript;
  phase 2 will validate residue identity against UniProt sequences.
- Not comparable head-to-head with AlphaMissense/REVEL headline numbers,
  which use different test sets and evaluation designs — that difference is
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

## License

MIT — see [LICENSE](LICENSE).
