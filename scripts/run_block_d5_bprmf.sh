#!/usr/bin/env bash
# Block D D5 — tuned no-code BPRMF baseline sweep.
# 3 d_model × 2 lr × 3 seeds = 18 runs.
#
# Sprint 6 H10c PASS for BPRMF + semantic codes used the default
# (d_model=64, lr=1e-3) no-code baseline. D5 tunes no-code BPRMF on val
# and re-tests H10c against the tuned variant — guards against tuning
# artefact in the no-code arm.
#
# Selection: argmax val NDCG@10 over (d_model, lr) cells, mean across
# seeds 42/43/44.

set -euo pipefail
cd "$(dirname "$0")/.."

D_MODELS=(32 64 128)
LRS=(1e-3 3e-4)
SEEDS=(42 43 44)

# Convert lr like "1e-3" → "1em3" for safer file names.
lr_tag() {
  echo "${1//[.\-]/}"
}

run_d5() {
  local d_model=$1
  local lr=$2
  local seed=$3
  local lr_t
  lr_t=$(lr_tag "$lr")
  local run_name="d5_bprmf_none_d${d_model}_lr${lr_t}_seed${seed}"
  echo "==== D5 $run_name ===="
  uv run python scripts/train_weak.py \
    --config-name weak_base \
    model.arch=bprmf \
    model.code_kind=none \
    code_variant=none \
    model.d_model="${d_model}" \
    trainer.lr="${lr}" \
    trainer.seed="${seed}" \
    run_name="${run_name}" 2>&1 | tail -3
}

for seed in "${SEEDS[@]}"; do
  for d_model in "${D_MODELS[@]}"; do
    for lr in "${LRS[@]}"; do
      run_d5 "$d_model" "$lr" "$seed"
    done
  done
done

echo "==== Block D D5 BPRMF sweep complete ===="
