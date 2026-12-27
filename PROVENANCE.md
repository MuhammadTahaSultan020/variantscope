# Provenance and pinned inputs

Every external input behind the reported metrics, pinned as exactly as
the source allows. The committed processed datasets are the canonical
snapshot; rerunning the download scripts fetches current releases and
warns when they differ from these pins.

| Input | Pin | Evidence |
|---|---|---|
| ClinVar `variant_summary.txt.gz` | Release last modified 21 December 2026; SHA-256 `7b4da8d74cd17ae08ea0d03d145b98116afdb540c48df309022e7392c58fe9b2` | `data/processed/data_card.json`; `src/build_dataset.py` warns on hash mismatch |
| UniProt reviewed human proteome (canonical + isoforms) | Release **2026_04** (04-November-2026), downloaded 25 December 2026; 20,429 canonical entries, 42,560 sequences | `data/processed/esm_mapping_report.json`; verified 26 December 2026 — fresh 2026_04 download reproduces the exact counts and all 66,133 committed WT residues validate (0 mismatches) |
| ESM2-8M ONNX model | `Xenova/esm2_t6_8M_UR50D` revision `361983e` (never `main`); `model_quantized.onnx` SHA-256 `39af2299897a0a320bcb7cc8e805eb40e900bbd6c83b3b73f5745fdd3994033d`; `vocab.txt` SHA-256 `0b82cc0a7c7cf9e567b1e5892d793285b9fbae822c964ca48696f7db44598e03` | `src/esm_features.py` verifies hashes on download |
| Python dependencies | Exact pins in `requirements.txt` / `environment.yml` | CI installs from `requirements.txt` |

## Committed file checksums (SHA-256)

```text
4ebd651bb92b66da5f674655e7d0000dd29475c25c09189cf68ab04860b3b737  data/processed/clinvar_missense_labeled.csv.gz
bec7fabb4ef0f1644743705eb3d8471d8286158fbeea9dae36d50b0b0f9dfaad  data/processed/variants_mapped.csv.gz
131949d58634c0f20775f0b44d28fd0cf65de596efced3b6367fabf32d0cb841  results/metrics.json
2d6e9ace4b8927856d174d510c75e48c4a6812587e7d06c14e9881b96a699d68  results/metrics_phase2.json
```

## Embedding cache invalidation

`src/esm_features.py` fingerprints every embedding chunk with a SHA-256
over the model revision, window size, and each task's accession,
position, mutant residue and exact window sequence. Cache files are
named with the fingerprint and store it internally; a mismatch (new
UniProt release, remapped variants, different model) forces
recomputation instead of silently reusing stale embeddings. Covered by
`tests/test_features_and_cache.py`.
