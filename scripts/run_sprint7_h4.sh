#!/usr/bin/env bash
# Sprint 7 Block H4 — flat / PQ / PCA controls.
# Trains 7 user-side variants × {compat_real} + (flat_K4096, pq_M3K256) × {compat_random_hash_user}
# on seeds 42 / 43 / 44 = 27 runs total. Item-side fixed at HSK content [16,8,8] m5.
# Sprint 2 baseline (HSK content compat_strong compat_real) is re-used from
# saved/catboost_compat_compat_strong_compat_real_seed{42,43,44}/ — not re-run.

set -euo pipefail
cd "$(dirname "$0")/.."

SEEDS=(42 43 44)

run() {
  local seed=$1
  local preset=$2
  local variant=$3
  local user_run=$4
  local compat_run=$5
  local tag=$6
  echo "==== seed=$seed preset=$preset variant=$variant tag=$tag ===="
  uv run python scripts/train_compat_reranker.py \
    --seed "$seed" \
    --variant "$variant" \
    --preset "$preset" \
    --user-codes-run "$user_run" \
    --user-codes-dir artifacts/user_codes \
    --compat-run "$compat_run" \
    --substrate-tag "$tag" 2>&1 | tail -3
}

for seed in "${SEEDS[@]}"; do
  # 1) flat_kmeans treatments
  for K in 256 1024 4096; do
    run "$seed" compat_flat_strong compat_real \
      "flat_kmeans_K${K}_seed${seed}" \
      "flat_kmeans_K${K}_user_x_hsk_item_seed${seed}" \
      "flat_K${K}"
  done
  # 2) PQ treatment
  run "$seed" compat_pq_strong compat_real \
    "pq_M3K256_seed${seed}" \
    "pq_M3K256_user_x_hsk_item_seed${seed}" \
    "pq_M3K256"
  # 3) PCA-16 treatment
  run "$seed" compat_flat_strong compat_real \
    "pca16_kmeans_K4096_seed${seed}" \
    "pca16_kmeans_K4096_user_x_hsk_item_seed${seed}" \
    "pca16_K4096"
  # 4) random_hash_user K=4096 baseline (H_S7_2)
  run "$seed" compat_flat_strong compat_random_hash_user \
    "flat_kmeans_K4096_seed${seed}" \
    "flat_kmeans_K4096_user_x_hsk_item_seed${seed}" \
    "flat_K4096"
  # 5) PQ random_hash_user baseline (H_S7_2 PQ-side mirror)
  run "$seed" compat_pq_strong compat_random_hash_user \
    "pq_M3K256_seed${seed}" \
    "pq_M3K256_user_x_hsk_item_seed${seed}" \
    "pq_M3K256"
done

echo "==== Sprint 7 H4 multi-seed runs complete ===="
