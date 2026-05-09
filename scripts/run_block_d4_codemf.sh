#!/usr/bin/env bash
# Block D D4 — CodeOnlyMF capacity sweep (D4.C).
#
# Flat K ∈ {128, 512, 2048} × 3 seeds = 9 runs (Sprint 7 covers K=256/1024/4096).

set -euo pipefail
cd "$(dirname "$0")/.."

SEEDS=(42 43 44)

for seed in "${SEEDS[@]}"; do
  for K in 128 512 2048; do
    echo "=== codemf_flat K=$K seed=$seed ==="
    uv run python scripts/train_codemf.py \
      --config-name codemf_flat \
      codes_run_name="flat_kmeans_K${K}_seed${seed}" \
      model.D=1 \
      model.K="${K}" \
      trainer.seed="${seed}" \
      run_name="codemf_flat_kmeans_K${K}_seed${seed}" 2>&1 | tail -3
  done
done

echo "==== Block D D4 CodeOnlyMF sweep complete ===="
