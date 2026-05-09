#!/usr/bin/env bash
# Code-level ablation for the weak-MF positive (plan P0-A3).
#
# HSK (D=3 в артефактах): прогоняем D_active = 1, 2 (полный D=3 уже есть).
# RQ-VAE (D=4 в артефактах): прогоняем D_active = 1, 2, 3 (полный D=4 есть).
#
# Ограничиваемся главным сравнением плана: BPRMF + FPMC, learnable, real vs
# permuted_uidstable, seeds 42/43/44.

set -euo pipefail

cd "$(dirname "$0")/.."
ROOT="$(pwd)"
LOG="${ROOT}/logs/weak_level_ablation.log"
mkdir -p "${ROOT}/logs"
: > "${LOG}"

run () {
  echo "" | tee -a "${LOG}"
  echo "CMD: $*" | tee -a "${LOG}"
  uv run "$@" 2>&1 | tee -a "${LOG}"
}

section () {
  echo "" | tee -a "${LOG}"
  echo "==== $* ====" | tee -a "${LOG}"
  date | tee -a "${LOG}"
}

# ---- HSK level ablation ----
for D_active in 1 2; do
  section "HSK D_active=${D_active} (BPRMF+FPMC, real+perm)"
  run python scripts/train_weak.py -m --config-name weak_base \
    model.arch=bprmf,fpmc \
    model.code_kind=learnable \
    model.code_D=${D_active} \
    code_variant=real,permuted_uidstable \
    trainer.seed=42,43,44 \
    "run_name=weak_\${model.arch}_hsk_lvl${D_active}_\${code_variant}_seed\${trainer.seed}"
done

# ---- RQ-VAE level ablation ----
for D_active in 1 2 3; do
  section "RQ-VAE D_active=${D_active} (BPRMF+FPMC, real+perm)"
  run python scripts/train_weak.py -m --config-name weak_base \
    model.arch=bprmf,fpmc \
    model.code_kind=learnable \
    model.code_D=${D_active} \
    model.code_K=256 \
    code_variant=real,permuted_uidstable \
    trainer.seed=42,43,44 \
    codes_dir=artifacts/user_codes \
    'codes_run_name=rqvae_D4_K256_seed${trainer.seed}' \
    "run_name=weak_rqvae_\${model.arch}_lvl${D_active}_\${code_variant}_seed\${trainer.seed}"
done

section "Level ablation sweep complete"
