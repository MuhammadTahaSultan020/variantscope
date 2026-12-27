# Demo model artifact

`classifier.onnx` is the exact LightGBM head served by the live demo
(https://muhammadtahasultan020.github.io/variantscope.html), committed
here so the shipped model is versioned with the code and data behind it.

- Size: 2,381,552 bytes
- SHA-256: `7703983840be7740aba659995c6095dc279bf1301c5b81357abc39f5b5e22834`
- Input: `input`, float32 `[None, 697]` (56 phase-1 features +
  320 ESM delta + 320 ESM mean + 1 WT log-odds)
- Outputs: `label`, `probabilities` `[None, 2]`
- Calibration: `calibration.json` in this directory
  (SHA-256 `ba89f0b053d8d2cc96b4e9f737bc826d7fca7d52b7e5e795621aacfea057cb5e`),
  Platt parameters fitted on gene-disjoint out-of-fold probabilities.
- Gene-disjoint metrics for this configuration: AUROC 0.896,
  AUPRC 0.8496, MCC 0.6061 (`results/metrics_phase2.json`).

The ESM2 model used with it in the browser is the pinned Xenova
`esm2_t6_8M_UR50D` revision `361983e` quantized ONNX with hidden states
exposed (SHA-256 `dd011a9c552dfc63ca0e9d027e0d44e6fc12cc4b1d4f61d6fceb536f9f9eb068`,
identical to the file served by the live demo; see `PROVENANCE.md`).

## Regenerating

```bash
pip install -r requirements.txt
python src/esm_features.py    # UniProt mapping + ESM2 embeddings (checkpointed, cache-fingerprinted)
python src/train_phase2.py    # phase-2 ablation + out-of-fold probabilities
python src/export_demo.py     # retrains on all 66,133 variants, exports demo/classifier.onnx + calibration.json
```

Note: embedding regeneration is compute-bound (about 126k ESM2 forward
passes over ±100 aa windows); on a small CPU this takes hours, which is
why the exported artifact is committed.
