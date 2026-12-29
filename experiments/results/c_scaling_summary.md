# Block C, ESM2 scaling results (complete 2026-12-28)

Identical feature recipe and head at every size: ±100 aa window, WT +
mutant passes, delta + mean + WT log-odds (+56 AA features for
combined), LightGBM (500, lr 0.05, leaves 63, subsample 0.9,
colsample 0.25, balanced, seed 42). Identical rows and gene-disjoint
splits within each tier. Pooled out-of-fold metrics.

## Headline: n=8,000 identical rows, all four sizes
3,052 genes, prevalence 0.386, StratifiedGroupKFold(5, shuffle,
seed 42) on gene.

| Model | Zero-shot log-odds AUROC/AUPRC | Embeddings-only AUROC/AUPRC/MCC | Combined AUROC/AUPRC/MCC | Combined AUROC 95% CI (gene-cluster bootstrap) |
|---|---|---|---|---|
| ESM2-8M | 0.6487 / 0.6179 | 0.8733 / 0.8198 / 0.5473 | 0.8796 / 0.8286 / 0.5654 | 0.8684 to 0.8907 |
| ESM2-35M | 0.7284 / 0.7130 | 0.8925 / 0.8481 / 0.5994 | 0.8960 / 0.8520 / 0.6093 | 0.8859 to 0.9060 |
| ESM2-150M | 0.8133 / 0.7993 | 0.9170 / 0.8812 / 0.6697 | 0.9189 / 0.8834 / 0.6711 | 0.9100 to 0.9273 |
| ESM2-650M | 0.8777 / 0.8577 | 0.9348 / 0.9054 / 0.7156 | 0.9366 / 0.9085 / 0.7215 | 0.9293 to 0.9435 |

Paired AUROC gain vs 8M (gene-cluster bootstrap, 1,000 resamples,
seed 42): 35M +0.0165 (0.0118 to 0.0215), 150M +0.0393 (0.0329 to 0.0464),
650M +0.0572 (0.0493 to 0.0650); no resample ≤0 for any size. Per-fold
combined AUROC SD 0.013 to 0.014 at every size.

## Supplementary full-data pair: n=66,133, 8M vs 35M
Identical rows, original GroupKFold(5) gene-disjoint protocol.
8M combined 0.8960/0.8496/0.6061 reproduces the published headline
exactly, validating the pipeline. 35M combined 0.9122/0.8758/0.6465
(+0.0162 AUROC vs 8M, consistent with the 8k paired gain +0.0165).
Embeddings-only: 8M 0.8913/0.8434/0.5940, 35M 0.9092/0.8722/0.6362.
Zero-shot: 8M 0.6443/0.6110, 35M 0.7231/0.7056.

## Interim tiers (consistent ordering)
- Primary n=5,000 (2,344 genes): combined AUROC 8M 0.8733,
  35M 0.8930, 150M 0.9192.
- Nested n=2,000 (1,268 genes): combined AUROC 8M 0.8557,
  35M 0.8898, 150M 0.9175, 650M 0.9287.
Absolute AUROC rises with training-set size within a model size
(e.g. 8M 0.856 @2k → 0.880 @8k → 0.896 @66k), so cross-tier
comparisons must not be read as model-size effects; within-tier
identical-rows differences are the scaling estimate.

## Interpretation
Scaling gains are large and monotone under strict gene-disjoint
evaluation: the 8M browser model retains most of the signal in
absolute terms but leaves +0.057 AUROC on the table vs 650M, and
zero-shot log-odds alone at 650M (0.878) matches the supervised 8M
combined head (0.880) on identical rows. AA features add only
+0.002 to 0.006 AUROC over embeddings-only at every size. The
efficiency frontier (c_efficiency.md) is therefore a genuine
trade-off, not a free lunch: 8M is the only comfortably
browser-deployable size (8.06 MB, 0.13 s/seq contended), 35M
(34.75 MB) buys +0.016 AUROC at ~4.3× size and ~5× single-seq
latency, 150M/650M are server models.

## Limitations
Quantized batch-composition noise (8M re-embed wt corr 0.996);
8M rows reused from repo embeddings while larger sizes embedded
fresh with batch 64/64/32; throughput measured under shared-CPU
contention early and uncontended later (both reported in
c_efficiency.md); subsample tiers estimate scaling on 8k rows, with
full-data confirmation only for 8M vs 35M; fold prevalence varies
0.34 to 0.42 from gene grouping.

Files: results/c_scaling_results{,_nested,_8k,_full}.json,
results/c_bootstrap_8k.json, results/c_oof_*.npz,
results/c_efficiency.md, scripts/c_esm_scaling.py,
scripts/c_sequencer.sh, data/c_subsample{,_nested,8k}.csv.gz,
data/c_embeddings_*.npz, data/esm2_<size>_onnx/ (pinned revisions,
sha256 in download_meta.json). Nothing published.
