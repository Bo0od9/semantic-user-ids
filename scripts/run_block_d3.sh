#!/usr/bin/env bash
# Block D D3 — matched-budget GraphSID reranker.
#
# D3.1 matched-large (~1200 leaves): HSK B[32,16,8] m3 vs Louvain D3 (default res=1.0).
# D3.2 matched-small (~575 leaves): HSK B[16,8,8] m5 (Sprint 2 baseline) vs
#       Louvain D3 res=0.75 (~458-604 observed).
#
# Reranker variants: compat_real, compat_permuted_user.
# Seeds: 42, 43, 44 (seed 44 Louvain res=0.75 may need separate build).
#
# Total primary D3: 4 substrates × 3 seeds × 2 variants = 24 runs
#   (excluding existing matched-small content-HSK Sprint 2 baseline reuse).

set -euo pipefail
cd "$(dirname "$0")/.."

SEEDS=(42 43 44)
VARIANTS=(compat_real compat_permuted_user)

run_d3() {
  local seed=$1
  local preset=$2
  local variant=$3
  local user_run=$4
  local user_codes_dir=$5
  local compat_run=$6
  local substrate_tag=$7
  echo "==== D3 seed=$seed preset=$preset variant=$variant substrate=$substrate_tag ===="
  uv run python scripts/train_compat_reranker.py \
    --seed "$seed" \
    --variant "$variant" \
    --preset "$preset" \
    --user-codes-run "$user_run" \
    --user-codes-dir "$user_codes_dir" \
    --compat-run "$compat_run" \
    --substrate-tag "$substrate_tag" \
    --run-tag "matched" 2>&1 | tail -3
}

for seed in "${SEEDS[@]}"; do
  # 1) D3.1 matched-large content-HSK B[32,16,8] m3 (~1300 leaves)
  for variant in "${VARIANTS[@]}"; do
    run_d3 "$seed" compat_strong "$variant" \
      "hskmeans_B32-16-8_m3_seed${seed}" \
      "research/hskmeans/artifacts/user_codes" \
      "hskmeans_B32-16-8_m3_user_x_hsk_item_seed${seed}" \
      "content_hsk_B32168_m3"
  done
  # 2) D3.2 matched-small Louvain D3 res=0.75 (~458-604 leaves)
  if [[ -f "research/hskmeans/artifacts/user_codes/louvain_user_D3_res0p75_seed${seed}/extraction.json" ]]; then
    for variant in "${VARIANTS[@]}"; do
      run_d3 "$seed" compat_strong "$variant" \
        "louvain_user_D3_res0p75_seed${seed}" \
        "research/hskmeans/artifacts/user_codes" \
        "louvain_user_x_louvain_item_res0p75_seed${seed}" \
        "louvain_res0p75"
    done
  else
    echo "SKIP: louvain_user_D3_res0p75_seed${seed} not yet built"
  fi
done

echo "==== Block D D3 multi-seed runs complete ===="
