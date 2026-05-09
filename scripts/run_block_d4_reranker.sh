#!/usr/bin/env bash
# Block D D4 — flat / PQ capacity sweep CatBoost compat reranker.
#
# Flat K ∈ {128, 512, 2048} × seeds × {real, random_hash_user} = 18 runs
# PQ M=2 K ∈ {32, 64, 128} × seeds × {real, random_hash_user} = 18 runs
# PQ M=3 K ∈ {16, 32, 64} × seeds × {real, random_hash_user} = 18 runs
#
# Total: 54 reranker runs (Sprint 7 K=256/1024/4096 baselines reused).

set -euo pipefail
cd "$(dirname "$0")/.."

SEEDS=(42 43 44)
VARIANTS=(compat_real compat_random_hash_user)

run_d4() {
  local seed=$1
  local preset=$2
  local variant=$3
  local user_run=$4
  local compat_run=$5
  local substrate_tag=$6
  echo "==== D4 seed=$seed preset=$preset variant=$variant tag=$substrate_tag ===="
  uv run python scripts/train_compat_reranker.py \
    --seed "$seed" \
    --variant "$variant" \
    --preset "$preset" \
    --user-codes-run "$user_run" \
    --user-codes-dir artifacts/user_codes \
    --compat-run "$compat_run" \
    --substrate-tag "$substrate_tag" 2>&1 | tail -3
}

for seed in "${SEEDS[@]}"; do
  # Flat K extensions
  for K in 128 512 2048; do
    for variant in "${VARIANTS[@]}"; do
      run_d4 "$seed" compat_flat_strong "$variant" \
        "flat_kmeans_K${K}_seed${seed}" \
        "flat_kmeans_K${K}_user_x_hsk_item_seed${seed}" \
        "flat_K${K}"
    done
  done
  # PQ M=2 sweep
  for K in 32 64 128; do
    for variant in "${VARIANTS[@]}"; do
      run_d4 "$seed" compat_pq_strong_M2 "$variant" \
        "pq_M2K${K}_seed${seed}" \
        "pq_M2K${K}_user_x_hsk_item_seed${seed}" \
        "pq_M2K${K}"
    done
  done
  # PQ M=3 sweep
  for K in 16 32 64; do
    for variant in "${VARIANTS[@]}"; do
      run_d4 "$seed" compat_pq_strong "$variant" \
        "pq_M3K${K}_seed${seed}" \
        "pq_M3K${K}_user_x_hsk_item_seed${seed}" \
        "pq_M3K${K}"
    done
  done
done

echo "==== Block D D4 reranker sweep complete ===="
