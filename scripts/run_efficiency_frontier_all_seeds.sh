#!/usr/bin/env bash
# Sprint 3 — multi-seed efficiency frontier sweep wrapper.
#
# Runs `scripts/run_efficiency_frontier.py` for seeds 42/43/44 sequentially,
# then aggregate / stats / plot. Each seed run includes all 5 compat
# variants (real + 4 controls) and the classic permuted_uidstable control
# for hsk_prefix3 in one CLI invocation, so common artefacts are loaded
# only once per seed.
#
# Usage:
#   bash scripts/run_efficiency_frontier_all_seeds.sh             # default M-list
#   bash scripts/run_efficiency_frontier_all_seeds.sh 50 100 500  # custom M-list

set -euo pipefail

cd "$(dirname "$0")/.."

M_LIST=("$@")
if [[ ${#M_LIST[@]} -eq 0 ]]; then
    M_LIST=(50 100 200 500 1000 2000 5000 10000)
fi

VARIANTS=(real compat_permuted_user compat_permuted_item compat_random_hash_item compat_random_hash_user)

echo "=== Sprint 3 efficiency frontier sweep ==="
echo "M-list: ${M_LIST[*]}"
echo "variants: ${VARIANTS[*]}"
echo ""

for SEED in 42 43 44; do
    echo ">>> seed=${SEED}"
    uv run python scripts/run_efficiency_frontier.py \
        --seed "${SEED}" \
        --M-list "${M_LIST[@]}" \
        --variants "${VARIANTS[@]}" \
        --include-permuted-uidstable-prefix \
        --top-k 10
    echo "<<< seed=${SEED} done"
done

echo ""
echo "=== Aggregation ==="
uv run python scripts/aggregate_efficiency_frontier.py --seeds 42 43 44

echo ""
echo "=== Statistics ==="
uv run python scripts/stats_efficiency_frontier.py --seeds 42 43 44

echo ""
echo "=== Plots ==="
uv run python scripts/plot_efficiency_frontier.py --seeds 42 43 44

echo ""
echo "=== Manifest update ==="
for SEED in 42 43 44; do
    OUT_DIR="saved/efficiency_frontier/seed${SEED}"
    if [[ -f "${OUT_DIR}/config.json" ]]; then
        echo "manifest entry for seed=${SEED}: ${OUT_DIR}"
    fi
done

echo ""
echo "Sprint 3 sweep DONE."
