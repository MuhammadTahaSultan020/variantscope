#!/bin/bash
# Block C sequencer: wait for Block A core to finish (CPU priority),
# then complete scaling fully, checkpointed at every chunk.
cd ~/workspace/cancer-ai-project/paper || exit 1
PY=~/workspace/cancer-ai-project/.venv/bin/python
exec >> results/c_pipeline2.log 2>&1
echo "[$(date -Is)] sequencer started; waiting for Block A processes to clear"
clear_count=0
while [ $clear_count -lt 3 ]; do
  if pgrep -f 'python a[1-6]_[a-z_]+\.py' > /dev/null; then
    clear_count=0
  else
    clear_count=$((clear_count + 1))
  fi
  sleep 60
done
echo "[$(date -Is)] Block A clear; waiting for any running c embed to finish"
while pgrep -f 'python scripts/c_esm_scaling\.py embed' > /dev/null; do
  sleep 60
done
run() { echo "[$(date -Is)] STEP: $*"; "$@" || echo "[$(date -Is)] STEP FAILED: $*"; }
run $PY scripts/c_esm_scaling.py embed 650m nested 250
for s in 8m 35m 150m; do run $PY scripts/c_esm_scaling.py extract-nested $s; done
[ -f results/c_scaling_results.json ] || run $PY scripts/c_esm_scaling.py train primary
[ -f results/c_scaling_results_nested.json ] || run $PY scripts/c_esm_scaling.py train nested
run $PY scripts/c_esm_scaling.py embed-file 35m c_ext_primary.csv.gz 35m_ext 500
run $PY scripts/c_esm_scaling.py embed-file 150m c_ext_primary.csv.gz 150m_ext 500
run $PY scripts/c_esm_scaling.py embed-file 650m c_ext_650m.csv.gz 650m_ext 250
for s in 35m 150m 650m; do [ -f data/c_embeddings_${s}_8k.npz ] || run $PY scripts/c_esm_scaling.py assemble-8k $s; done
[ -f results/c_scaling_results_8k.json ] || run $PY scripts/c_esm_scaling.py train 8k
ln -sf ../../repo/data/processed/variants_mapped.csv.gz data/c_full_variants.csv.gz
run $PY scripts/c_esm_scaling.py embed-file 35m c_full_variants.csv.gz 35m_full 1000
[ -f results/c_scaling_results_full.json ] || run $PY scripts/c_esm_scaling.py train-full
echo "[$(date -Is)] SEQUENCER DONE"
