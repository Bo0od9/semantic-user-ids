#!/usr/bin/env bash
# Block D D2 — A2-compatible compat reranker.
# 4 substrates × 3 seeds × 2 variants {compat_real, compat_permuted_user}
# = 24 reranker runs.
#
# Compat tables: a2_*_seed{42,43,44}/ (built with
# build_compatibility_tables.py --source-splits train val --out-namespace a2_).
#
# Per-user listens: train ∪ val (use_a2_listens=True, train_compat_reranker.py
# --use-a2-listens). Tag: __a2.
#
# Saved/ paths:
#   catboost_compat_compat_strong_compat_real__a2_seed{seed}/                 (content-HSK)
#   catboost_compat_compat_strong_compat_real__substrate_n2v__a2_seed{seed}/ (n2v)
#   catboost_compat_compat_strong_compat_real__substrate_louvain__a2_seed{seed}/
#   catboost_compat_compat_flat_strong_compat_real__substrate_flat_K1024__a2_seed{seed}/
# (and ..._compat_permuted_user__a2_... mirrors).

set -euo pipefail
cd "$(dirname "$0")/.."

SEEDS=(42 43 44)

run_a2() {
  local seed=$1
  local preset=$2
  local variant=$3
  local user_run=$4
  local user_codes_dir=$5
  local compat_run=$6
  local substrate_tag=$7
  local extra_args=${8:-}
  echo "==== seed=$seed preset=$preset variant=$variant substrate=$substrate_tag tag=a2 ===="
  uv run python scripts/train_compat_reranker.py \
    --seed "$seed" \
    --variant "$variant" \
    --preset "$preset" \
    --user-codes-run "$user_run" \
    --user-codes-dir "$user_codes_dir" \
    --compat-run "$compat_run" \
    --substrate-tag "$substrate_tag" \
    --use-a2-listens \
    $extra_args 2>&1 | tail -3
}

for seed in "${SEEDS[@]}"; do
  # 1) content-HSK substrate (default user_codes_dir)
  for variant in compat_real compat_permuted_user; do
    run_a2 "$seed" compat_strong "$variant" \
      "hskmeans_B16-8-8_m5_seed${seed}" \
      "research/hskmeans/artifacts/user_codes" \
      "a2_hsk_user_x_hsk_item_seed${seed}" \
      "content_hsk"
  done
  # 2) n2v substrate
  for variant in compat_real compat_permuted_user; do
    run_a2 "$seed" compat_strong "$variant" \
      "hsk_n2v_user_B16-8-8_m5_seed${seed}" \
      "research/hskmeans/artifacts/user_codes" \
      "a2_hsk_n2v_user_x_hsk_n2v_item_seed${seed}" \
      "n2v"
  done
  # 3) louvain substrate
  for variant in compat_real compat_permuted_user; do
    run_a2 "$seed" compat_strong "$variant" \
      "louvain_user_D3_seed${seed}" \
      "research/hskmeans/artifacts/user_codes" \
      "a2_louvain_user_x_louvain_item_seed${seed}" \
      "louvain"
  done
  # 4) flat-K1024 substrate
  for variant in compat_real compat_permuted_user; do
    run_a2 "$seed" compat_flat_strong "$variant" \
      "flat_kmeans_K1024_seed${seed}" \
      "artifacts/user_codes" \
      "a2_flat_kmeans_K1024_user_x_hsk_item_seed${seed}" \
      "flat_K1024"
  done
done

echo "==== Block D D2 A2-compat multi-seed runs complete ===="
