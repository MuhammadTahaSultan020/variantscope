# Block C, ESM2 scaling efficiency (measured 2026-12-27)

Machine: 4 vCPU AMD EPYC (AVX-512 VNNI), 7.8 GB RAM, ~1.5 shared CPUs
effective; other experiment blocks running concurrently (load average
6 to 11 during smokes). ONNX Runtime 1.32.0, int8-quantized Xenova exports,
4 intra-op threads, ±100 aa windows (mean window 187 aa, median 201).
Smoke = first 100 variants, WT + mutant forward passes, full-batch
warm-up excluded; single-seq latency = median of 20 batch-1 WT passes.
Throughput/latency are contended-machine numbers and are labelled as
such wherever used; relative ordering and size/memory are robust.

| Model | Params | Layers | Hidden dim | Quantized ONNX (MB) | Batch | Smoke throughput (seq/s) | s/variant WT+mut (batched) | Single-seq latency median (s) | Session load (s) | Peak RSS smoke (MB) | Sustained embed rate (seq/s) | Peak RSS embed (MB) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ESM2-8M (t6) | 8M | 6 | 320 | 8.06 | 64 | 10.30 | 0.194 | 0.130 | 1.0 | 1273 |, (repo embeddings reused) |, |
| ESM2-35M (t12) | 35M | 12 | 480 | 34.75 | 64 | 3.26 | 0.613 | 0.695 | 1.4 | 1448 | 3.27 (9,951 tasks, 3,043 s) | 1161 |
| ESM2-150M (t30) | 150M | 30 | 640 | 151.63 | 64 | 1.41 | 1.421 | 1.694 | 7.0 | 1839 | 0.98 (9,951 tasks, 10,160 s) | 1241 |
| ESM2-650M (t33) | 650M | 33 | 1280 | 656.79 | 32 | 0.28 | 7.05 | 5.422 | 26.9 | 2291 | ~0.35 (250-task WT chunks) | 2004 |

Notes
- Batch/thread tuning (35M, 64 seq): batch 64, 2 to 4 threads 10.0 to 11.0
  seq/s in a quieter moment; batch 16 only 6.2 to 7.1 seq/s. Contention
  therefore costs roughly 3× on this machine; uncontended rates are
  higher but were not cleanly measurable while other blocks ran.
- Feature dimension per variant (delta + mean + log-odds): 641 (8M),
  961 (35M), 1281 (150M), 2561 (650M); +56 AA features combined.
- Browser feasibility: 8M quantized is 8.06 MB with 0.13 s single-seq
  CPU latency here, comfortably browser-deployable (the existing demo
  form factor). 35M (34.75 MB, 0.70 s/seq contended, ~1.4 s/variant
  WT+mut single) is borderline: downloadable but slow on low-end
  devices, and the LightGBM head input grows to 1017 features. 150M
  (151.6 MB, 1.69 s/seq) and 650M (656.8 MB, 5.42 s/seq, ~2.3 GB RSS)
  are not browser-feasible for interactive use; they are server/batch
  models. Memory figures include Python + ORT arena, so browser WASM
  memory would differ, but the size/latency ordering is decisive.
- Full-data (66,133 variants; 125,974 WT+mut tasks) embedding time at
  sustained contended rates: 35M ~10.7 h, 150M ~35.7 h, 650M ~100 h.
  At quieter-moment tuning rates 35M would be ~3.2 h. This is why the
  scaling comparison uses a fixed identical-rows subsample (see
  EXPERIMENT-LOG section C), enlarged to n=8,000 for all four sizes
  under the revised no-hurry protocol, with a supplementary full-data
  35M run queued after the identical-rows comparison.
- Quantized outputs depend slightly on batch composition/padding:
  re-embedding the first 100 variants with 8M vs repo embeddings gave
  wt_hidden corr 0.996, mean_hidden 0.9996, delta corr 0.973. Each
  size is embedded with its own batch size (64/64/64/32); 8M rows are
  reused from the repo file. Documented limitation.
- Licence: Xenova repos carry no licence field; upstream
  facebook/esm2_* repos state MIT. Revisions pinned and sha256
  recorded in paper/data/esm2_<size>_onnx/download_meta.json.

## Uncontended sustained rates (later phases, other blocks finished)
- 35M: 6.6 seq/s (extension, chunk 500) to ~12.4 seq/s (full run,
  chunk 1000, gene-sorted file order); full 125,974 tasks completed.
- 150M: 1.9 seq/s (extension).
- 650M: 0.47 to 0.61 seq/s (nested mutant), ~1.13 seq/s (extension).
Rate differences across phases reflect contention, chunk size and
window-length mix; smoke table above remains the like-for-like
comparison (same 100 variants, same protocol).
