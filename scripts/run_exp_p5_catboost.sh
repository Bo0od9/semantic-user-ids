#!/usr/bin/env bash
# План §P5 — CatBoost ranker с user-item interaction features (G1).
# Запускает 7 базовых конфигураций на seed 42 (Logloss) и опционально
# повторяет ключевые real/permuted-сравнения с YetiRank.

set -euo pipefail

cd "$(dirname "$0")/.."

SEED="${SEED:-42}"
LOSS="${LOSS:-logloss}"

run() {
    local preset=$1
    local variant=$2
    local name="catboost_p5_${preset}_${variant}_${LOSS}_${SEED}"
    echo "=== $name ==="
    uv run python scripts/train_catboost_p5.py \
        feature_preset="$preset" \
        features_variant="$variant" \
        loss_mode="$LOSS" \
        trainer.seed="$SEED" \
        run_name="$name" \
        out_dir="saved/$name"
}

# 1. Stats-only baseline (real/permuted идентичны при отсутствии features).
run stats_only real

# 2. Continuous content interaction.
run content_int real
run content_int permuted

# 3. z_q (RQ-VAE) interaction.
run zq_int real
run zq_int permuted

# 4. HSK group-popularity features.
run hsk_int real
run hsk_int permuted

# 5. CodeOnlyMF score.
run codemf_int real
run codemf_int permuted

# 6. Full semantic stack.
run all_semantic real
run all_semantic permuted

echo "All P5 runs done (seed=$SEED, loss=$LOSS)."
