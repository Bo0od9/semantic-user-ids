#!/usr/bin/env bash
# Block D D1 — SASRec-score CatBoost reranker, SPLIT-AWARE rerun.
#
# Part-7 fix (docs/fix_instruction.md): the legacy
# ``_load_user_vec_artifact`` collapsed train/val/test SASRec user vectors
# into a single matrix using first-wins (test→val→train) priority,
# leaking test-state vectors into CatBoost training rows. This script
# reruns the primary family with ``--sasrec-score-state-source split_aware``
# so train rows use train_vecs, val rows use val_vecs, test rows use
# test_vecs.
#
# Primary family (M=1000): 7 CatBoost variants × 3 seeds = 21 runs.
# ``sasrec_only_order`` is split-agnostic (no CatBoost) and reuses the
# existing legacy runs.

set -euo pipefail
cd "$(dirname "$0")/.."

SEEDS=(42 43 44)
# CatBoost variants — sasrec_only_order skipped (no CatBoost, no sasrec_score
# feature, results identical to legacy).
PRIMARY_VARIANTS=(
  sasrec_score_only_catboost
  sasrec_compat_real
  sasrec_compat_permuted_user
  sasrec_compat_permuted_item
  sasrec_compat_random_hash_user
  sasrec_compat_random_hash_item
  stats_only
)

run_d1_splitaware() {
  local seed=$1
  local variant=$2
  local top_M=$3
  echo "==== D1 split-aware seed=$seed variant=$variant M=$top_M ===="
  uv run python scripts/train_sasrec_compat_reranker.py \
    --seed "$seed" \
    --variant "$variant" \
    --top-M "$top_M" \
    --cohort 1500_diagnostic \
    --sasrec-score-state-source split_aware 2>&1 | tail -3
}

for seed in "${SEEDS[@]}"; do
  for variant in "${PRIMARY_VARIANTS[@]}"; do
    run_d1_splitaware "$seed" "$variant" 1000
  done
done

echo "==== Block D D1 split-aware rerun complete ===="
