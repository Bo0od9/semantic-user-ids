#!/usr/bin/env bash
# Experiment 4.5 — CatBoost ranker, seed 42, variant B (no audio).
# Runs 7 configurations: no-codes baseline + {rqvae, rkmeans, hskmeans} × {real, permuted}.

set -euo pipefail

cd "$(dirname "$0")/.."

# 1. Baseline without codes
uv run python scripts/train_catboost.py \
    code_kind=none run_name=catboost_4_5_none_none_42 out_dir=saved/catboost_4_5_none_none_42

# 2. RQ-VAE real
uv run python scripts/train_catboost.py \
    code_kind=rqvae code_variant=real \
    codes_dir=artifacts/user_codes codes_run_name=rqvae_D4_K256_seed42 \
    run_name=catboost_4_5_rqvae_real_42 out_dir=saved/catboost_4_5_rqvae_real_42

# 3. rkmeans real
uv run python scripts/train_catboost.py \
    code_kind=rkmeans code_variant=real \
    codes_dir=research/rkmeans/artifacts/user_codes codes_run_name=rkmeans_D4_K256_seed42 \
    run_name=catboost_4_5_rkmeans_real_42 out_dir=saved/catboost_4_5_rkmeans_real_42

# 4. hskmeans real
uv run python scripts/train_catboost.py \
    code_kind=hskmeans code_variant=real \
    codes_dir=research/hskmeans/artifacts/user_codes codes_run_name=hskmeans_B16-8-8_m5_seed42 \
    run_name=catboost_4_5_hskmeans_real_42 out_dir=saved/catboost_4_5_hskmeans_real_42

# 5. RQ-VAE permuted
uv run python scripts/train_catboost.py \
    code_kind=rqvae code_variant=permuted \
    codes_dir=artifacts/user_codes codes_run_name=rqvae_D4_K256_seed42 \
    run_name=catboost_4_5_rqvae_permuted_42 out_dir=saved/catboost_4_5_rqvae_permuted_42

# 6. rkmeans permuted
uv run python scripts/train_catboost.py \
    code_kind=rkmeans code_variant=permuted \
    codes_dir=research/rkmeans/artifacts/user_codes codes_run_name=rkmeans_D4_K256_seed42 \
    run_name=catboost_4_5_rkmeans_permuted_42 out_dir=saved/catboost_4_5_rkmeans_permuted_42

# 7. hskmeans permuted
uv run python scripts/train_catboost.py \
    code_kind=hskmeans code_variant=permuted \
    codes_dir=research/hskmeans/artifacts/user_codes codes_run_name=hskmeans_B16-8-8_m5_seed42 \
    run_name=catboost_4_5_hskmeans_permuted_42 out_dir=saved/catboost_4_5_hskmeans_permuted_42

echo "All 7 runs done."
