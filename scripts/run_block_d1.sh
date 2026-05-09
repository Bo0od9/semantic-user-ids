#!/usr/bin/env bash
# Block D D1 — SASRec-score CatBoost reranker.
# Primary family (M=1000): 8 variants × 3 seeds = 24 runs
#   sasrec_only_order, sasrec_score_only_catboost, sasrec_compat_real,
#   sasrec_compat_permuted_user, sasrec_compat_permuted_item,
#   sasrec_compat_random_hash_user, sasrec_compat_random_hash_item, stats_only
#
# Exploratory M sweep (separate Holm-3 correction):
#   {sasrec_only_order, sasrec_compat_real} × M ∈ {100, 500, 5000} × 3 seeds = 18 runs
#
# Optional full-test sasrec_only_order baseline (separate descriptive):
#   sasrec_only_order × M=1000 × 3 seeds × cohort=full_test = 3 runs
#
# Total: 24 + 18 + 3 = 45 runs (primary + exploratory + descriptive).

set -euo pipefail
cd "$(dirname "$0")/.."

SEEDS=(42 43 44)
PRIMARY_VARIANTS=(
  sasrec_only_order
  sasrec_score_only_catboost
  sasrec_compat_real
  sasrec_compat_permuted_user
  sasrec_compat_permuted_item
  sasrec_compat_random_hash_user
  sasrec_compat_random_hash_item
  stats_only
)
EXPLORATORY_VARIANTS=(sasrec_only_order sasrec_compat_real)
EXPLORATORY_M=(100 500 5000)

run_d1() {
  local seed=$1
  local variant=$2
  local top_M=$3
  local cohort=${4:-1500_diagnostic}
  echo "==== D1 seed=$seed variant=$variant M=$top_M cohort=$cohort ===="
  uv run python scripts/train_sasrec_compat_reranker.py \
    --seed "$seed" \
    --variant "$variant" \
    --top-M "$top_M" \
    --cohort "$cohort" 2>&1 | tail -3
}

# 1) Primary family: M=1000.
for seed in "${SEEDS[@]}"; do
  for variant in "${PRIMARY_VARIANTS[@]}"; do
    run_d1 "$seed" "$variant" 1000 1500_diagnostic
  done
done

# 2) Exploratory M sweep on key contrasts.
for seed in "${SEEDS[@]}"; do
  for variant in "${EXPLORATORY_VARIANTS[@]}"; do
    for top_M in "${EXPLORATORY_M[@]}"; do
      run_d1 "$seed" "$variant" "$top_M" 1500_diagnostic
    done
  done
done

# 3) Descriptive full-test sasrec_only_order baseline.
for seed in "${SEEDS[@]}"; do
  run_d1 "$seed" sasrec_only_order 1000 full_test
done

echo "==== Block D D1 multi-seed runs complete ===="
