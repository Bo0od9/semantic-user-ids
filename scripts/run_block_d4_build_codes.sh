#!/usr/bin/env bash
# Block D D4 — build flat K extensions + PQ sweep user codes.
#
# Flat K ∈ {128, 512, 2048} × 3 seeds = 9 user_codes
# PQ M=2,K∈{32,64,128} × 3 seeds = 9 user_codes
# PQ M=3,K∈{16,32,64} × 3 seeds = 9 user_codes
#
# Total: 27 user_codes builds (Sprint 7 already covers K=256/1024/4096
# and PQ M=3,K=256). All builds use sasrec_content_seed{seed}_mean as
# the source run and write to artifacts/user_codes/.

set -euo pipefail
cd "$(dirname "$0")/.."

SEEDS=(42 43 44)

build_flat() {
  local seed=$1
  local K=$2
  uv run python scripts/build_flat_user_codes.py \
    --scheme flat_kmeans --K "$K" --seed "$seed" 2>&1 | tail -2
}

build_pq() {
  local seed=$1
  local M=$2
  local K=$3
  uv run python scripts/build_flat_user_codes.py \
    --scheme pq --M "$M" --K "$K" --seed "$seed" 2>&1 | tail -2
}

for seed in "${SEEDS[@]}"; do
  for K in 128 512 2048; do
    echo "=== flat K=$K seed=$seed ==="
    build_flat "$seed" "$K"
  done
  for K in 32 64 128; do
    echo "=== pq M=2 K=$K seed=$seed ==="
    build_pq "$seed" 2 "$K"
  done
  for K in 16 32 64; do
    echo "=== pq M=3 K=$K seed=$seed ==="
    build_pq "$seed" 3 "$K"
  done
done

echo "==== Block D D4 user-codes builds complete ===="
