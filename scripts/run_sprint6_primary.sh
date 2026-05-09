#!/usr/bin/env bash
# Sprint 6 primary-family runs (Block C, D, E).
#
# Usage:
#     bash scripts/run_sprint6_primary.sh             # all seeds 42 43 44
#     bash scripts/run_sprint6_primary.sh 42          # single seed
#     bash scripts/run_sprint6_primary.sh 42 --skip-sasrec  # skip Block E
#
# Total wallclock per pre-registration §13: ~6 h on MPS for all seeds.
# Block-by-block:
#   Block C (CatBoost reranker prefix variants):  12 runs × 3 min ≈ 36 min
#   Block C (CodeOnlyMF HSK):                      9 runs × 8 min ≈ 72 min
#   Block C (BPRMF prefix):                        6 runs × 8 min ≈ 48 min
#   Block D (CatBoost adaptive):                   6 runs × 3 min ≈ 18 min
#   Block D (HSK retrieval adaptive):              6 runs × 4 min ≈ 24 min
#   Block E (SASRec gated prefix):                 6 runs × 18 min ≈ 108 min
# Phase 3a val-sweep is handled by run_adaptive_prefix.py itself.
#
# Outputs land under saved/<run>/per_user_at10.npz (CatBoost / weak /
# CodeOnlyMF) and research/hskmeans/saved/<run>/per_user.parquet
# (HSK retrieval). Run scripts/stats_sprint6.py after each block to
# update results/stats_sprint6.csv incrementally.

set -euo pipefail

SEEDS=()
SKIP_SASREC=0
SKIP_BLOCK_C=0
SKIP_BLOCK_D=0
for arg in "$@"; do
    case "$arg" in
        --skip-sasrec) SKIP_SASREC=1 ;;
        --skip-block-c) SKIP_BLOCK_C=1 ;;
        --skip-block-d) SKIP_BLOCK_D=1 ;;
        *) SEEDS+=("$arg") ;;
    esac
done
if [ ${#SEEDS[@]} -eq 0 ]; then
    SEEDS=(42 43 44)
fi
echo "[sprint6] seeds: ${SEEDS[*]}"

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO_ROOT"

# ----------------------------------------------------------------------
# Block C — H9 (CatBoost prefix-token reranker)
# ----------------------------------------------------------------------
if [ "$SKIP_BLOCK_C" -eq 0 ]; then
    for SEED in "${SEEDS[@]}"; do
        echo "[H9a/b][seed=$SEED] CatBoost compat_strong_prefix compat_real"
        uv run python scripts/train_compat_reranker.py \
            --preset compat_strong_prefix --variant compat_real --seed "$SEED"

        echo "[H9b][seed=$SEED] CatBoost compat_strong_prefix prefix_permuted_user"
        uv run python scripts/train_compat_reranker.py \
            --preset compat_strong_prefix --variant prefix_permuted_user --seed "$SEED"
    done

    # ------------------------------------------------------------------
    # Block C — H10a/b (CodeOnlyMF on HSK)
    # ------------------------------------------------------------------
    for SEED in "${SEEDS[@]}"; do
        echo "[H10a baseline][seed=$SEED] codemf_hsk_learnable"
        uv run python scripts/train_codemf.py --config-name codemf_hsk_learnable \
            trainer.seed="$SEED"

        echo "[H10a/b treatment][seed=$SEED] codemf_hsk_prefix real"
        uv run python scripts/train_codemf.py --config-name codemf_hsk_prefix \
            trainer.seed="$SEED" code_variant=real

        echo "[H10b sanity][seed=$SEED] codemf_hsk_prefix permuted_uidstable"
        uv run python scripts/train_codemf.py --config-name codemf_hsk_prefix \
            trainer.seed="$SEED" code_variant=permuted_uidstable
    done

    # ------------------------------------------------------------------
    # Block C — H10c (BPRMF prefix vs raw)
    # ------------------------------------------------------------------
    for SEED in "${SEEDS[@]}"; do
        echo "[H10c baseline][seed=$SEED] BPRMF learnable real"
        uv run python scripts/train_weak.py --config-name weak_base \
            trainer.seed="$SEED" \
            model.arch=bprmf model.code_kind=learnable code_variant=real

        echo "[H10c treatment][seed=$SEED] BPRMF prefix_tokens real"
        uv run python scripts/train_weak.py --config-name weak_base \
            trainer.seed="$SEED" \
            model.arch=bprmf model.code_kind=prefix_tokens code_variant=real
    done
fi

# ----------------------------------------------------------------------
# Block D — H11 (CatBoost adaptive + HSK retrieval adaptive)
# ----------------------------------------------------------------------
if [ "$SKIP_BLOCK_D" -eq 0 ]; then
    for SEED in "${SEEDS[@]}"; do
        echo "[H11a][seed=$SEED] CatBoost compat_adaptive compat_real"
        uv run python scripts/train_compat_reranker.py \
            --preset compat_adaptive --variant compat_real --seed "$SEED"

        echo "[H11b][seed=$SEED] CatBoost compat_adaptive prefix_permuted_user"
        uv run python scripts/train_compat_reranker.py \
            --preset compat_adaptive --variant prefix_permuted_user --seed "$SEED"
    done

    for SEED in "${SEEDS[@]}"; do
        echo "[H11c][seed=$SEED] HSK retrieval adaptive_prefix real"
        uv run python research/hskmeans/scripts/run_adaptive_prefix.py \
            --seed "$SEED"
    done
fi

# ----------------------------------------------------------------------
# Block E — H12 (SASRec gated prefix branch)
# ----------------------------------------------------------------------
if [ "$SKIP_SASREC" -eq 0 ]; then
    for SEED in "${SEEDS[@]}"; do
        echo "[H12a][seed=$SEED] SASRec gated prefix real"
        uv run python scripts/train_weak.py --config-name weak_sasrec_gated \
            trainer.seed="$SEED" code_variant=real

        echo "[H12b][seed=$SEED] SASRec gated prefix permuted_uidstable"
        uv run python scripts/train_weak.py --config-name weak_sasrec_gated \
            trainer.seed="$SEED" code_variant=permuted_uidstable
    done
fi

echo "[sprint6] DONE — refresh stats with: uv run python scripts/stats_sprint6.py --allow-missing"
