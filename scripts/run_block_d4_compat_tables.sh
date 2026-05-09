#!/usr/bin/env bash
# Block D D4 — build compat tables for new flat / PQ user codes.
#
# 27 user_codes × 1 (item-side fixed = hsk_content B16-8-8 m5) = 27 compat tables.
# Item-side stays at HSK content [16,8,8] m5 (Sprint 7 §H4 invariant).

set -euo pipefail
cd "$(dirname "$0")/.."

SEEDS=(42 43 44)

build() {
  local seed=$1
  local user_run=$2
  local out_run=$3
  echo "==== compat table $out_run ===="
  uv run python scripts/build_compatibility_tables.py \
    --seed "$seed" \
    --user-run "$user_run" \
    --item-run "hsk_content_B16-8-8_m5_seed${seed}" \
    --user-codes-dir artifacts/user_codes \
    --out-run "$out_run" 2>&1 | tail -2
}

for seed in "${SEEDS[@]}"; do
  for K in 128 512 2048; do
    build "$seed" "flat_kmeans_K${K}_seed${seed}" "flat_kmeans_K${K}_user_x_hsk_item_seed${seed}"
  done
  for K in 32 64 128; do
    build "$seed" "pq_M2K${K}_seed${seed}" "pq_M2K${K}_user_x_hsk_item_seed${seed}"
  done
  for K in 16 32 64; do
    build "$seed" "pq_M3K${K}_seed${seed}" "pq_M3K${K}_user_x_hsk_item_seed${seed}"
  done
done

echo "==== Block D D4 compat table builds complete ===="
