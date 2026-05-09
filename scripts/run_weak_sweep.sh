#!/usr/bin/env bash
# Weak-model semantic-codes sweep.
#
# Phases:
#   1. baselines (no codes) for dot-product models
#   2. hskmeans dot-product learnable (real, permuted_uidstable)
#   3. hskmeans MLPRanker concat (real, permuted_uidstable)
#   4. RQ-VAE dot-product learnable (real, permuted_uidstable)
#   5. RQ-VAE MLPRanker concat (real, permuted_uidstable)
#   6. NeuMF: baselines + hskmeans learnable (real, permuted_uidstable)
#   7. NeuMF: RQ-VAE learnable (real, permuted_uidstable)
#
# All runs land in saved/weak_{arch}_... . Aggregated after.

set -euo pipefail

cd "$(dirname "$0")/.."
ROOT="$(pwd)"
LOG="${ROOT}/logs/weak_sweep.log"
mkdir -p "${ROOT}/logs"
: > "${LOG}"

section () {
  echo "" | tee -a "${LOG}"
  echo "==== $* ====" | tee -a "${LOG}"
  date | tee -a "${LOG}"
}

run () {
  echo "" | tee -a "${LOG}"
  echo "CMD: $*" | tee -a "${LOG}"
  uv run "$@" 2>&1 | tee -a "${LOG}"
}

# ------- Phase 1: baselines (no codes) -------
section "Phase 1: dot-product baselines no_codes"
run python scripts/train_weak.py -m --config-name weak_base \
  model.arch=bprmf,fpmc,twotower,mlpranker \
  model.code_kind=none \
  code_variant=none \
  trainer.seed=42,43,44

# ------- Phase 2: hskmeans dot-product learnable real+permuted -------
section "Phase 2: hskmeans dot-product learnable"
run python scripts/train_weak.py -m --config-name weak_base \
  model.arch=bprmf,fpmc,twotower,mlpranker \
  model.code_kind=learnable \
  code_variant=real,permuted_uidstable \
  trainer.seed=42,43,44

# ------- Phase 3: hskmeans MLPRanker concat -------
section "Phase 3: hskmeans MLPRanker concat"
run python scripts/train_weak.py -m --config-name weak_base \
  model.arch=mlpranker \
  model.code_kind=concat \
  code_variant=real,permuted_uidstable \
  trainer.seed=42,43,44

# ------- Phase 4: RQ-VAE dot-product learnable -------
section "Phase 4: RQ-VAE dot-product learnable"
run python scripts/train_weak.py -m --config-name weak_base \
  model.arch=bprmf,fpmc,twotower,mlpranker \
  model.code_kind=learnable \
  code_variant=real,permuted_uidstable \
  trainer.seed=42,43,44 \
  codes_dir=artifacts/user_codes \
  'codes_run_name=rqvae_D4_K256_seed${trainer.seed}' \
  model.code_D=4 model.code_K=256 \
  'run_name=weak_rqvae_${model.arch}_${model.code_kind}_${code_variant}_seed${trainer.seed}'

# ------- Phase 5: RQ-VAE MLPRanker concat -------
section "Phase 5: RQ-VAE MLPRanker concat"
run python scripts/train_weak.py -m --config-name weak_base \
  model.arch=mlpranker \
  model.code_kind=concat \
  code_variant=real,permuted_uidstable \
  trainer.seed=42,43,44 \
  codes_dir=artifacts/user_codes \
  'codes_run_name=rqvae_D4_K256_seed${trainer.seed}' \
  model.code_D=4 model.code_K=256 \
  'run_name=weak_rqvae_${model.arch}_${model.code_kind}_${code_variant}_seed${trainer.seed}'

# ------- Phase 6: NeuMF — baselines + hskmeans learnable -------
# NeuMF is expensive (per-(u,i) MLP scoring at eval). Short: 3 epochs,
# eval per epoch, no early stop so we don't waste the first eval.
section "Phase 6: NeuMF no_codes baseline"
run python scripts/train_weak.py -m --config-name weak_base \
  model.arch=neumf \
  model.code_kind=none \
  code_variant=none \
  trainer.loss_kind=neumf_bce \
  trainer.epochs=3 trainer.eval_every=0 \
  trainer.early_stopping_patience=99 \
  trainer.seed=42,43,44

section "Phase 6: NeuMF hskmeans learnable"
run python scripts/train_weak.py -m --config-name weak_base \
  model.arch=neumf \
  model.code_kind=learnable \
  code_variant=real,permuted_uidstable \
  trainer.loss_kind=neumf_bce \
  trainer.epochs=3 trainer.eval_every=0 \
  trainer.early_stopping_patience=99 \
  trainer.seed=42,43,44

# ------- Phase 7: NeuMF RQ-VAE -------
section "Phase 7: NeuMF RQ-VAE learnable"
run python scripts/train_weak.py -m --config-name weak_base \
  model.arch=neumf \
  model.code_kind=learnable \
  code_variant=real,permuted_uidstable \
  trainer.loss_kind=neumf_bce \
  trainer.epochs=3 trainer.eval_every=0 \
  trainer.early_stopping_patience=99 \
  trainer.seed=42,43,44 \
  codes_dir=artifacts/user_codes \
  'codes_run_name=rqvae_D4_K256_seed${trainer.seed}' \
  model.code_D=4 model.code_K=256 \
  'run_name=weak_rqvae_${model.arch}_${model.code_kind}_${code_variant}_seed${trainer.seed}'

section "Sweep complete"
