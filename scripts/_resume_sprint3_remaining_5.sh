#!/usr/bin/env bash
# Block C+ resume — re-run the 5 missing exclude_seen runs after user
# interrupted the parallel sweep at run 5/6 (louvain/n2v) and 6/6 (content).
#
# 13/18 already completed (saved/<subdir>/seed{seed}/summary.csv with
# ``effective_seen_policy`` column verified post-fix).
#
# Remaining 5 (all exclude_seen):
#   content seed=44
#   louvain seed=43
#   louvain seed=44
#   n2v     seed=43
#   n2v     seed=44
#
# Wall-clock estimate: ~22 min/run. Sequential = ~110 min. Parallel by
# substrate (3 wrappers like the original sweep) = ~50 min.
#
# Usage:
#   bash scripts/_resume_sprint3_remaining_5.sh
# Or run each substrate in a separate background shell to parallelise.

set -euo pipefail
cd "$(dirname "$0")/.."

VARIANTS=(real compat_permuted_user compat_permuted_item compat_random_hash_item compat_random_hash_user)
M_LIST=(50 100 200 500 1000 2000 5000 10000)

run_one() {
    local seed="$1"
    local user_codes="$2"
    local item_codes="$3"
    local compat_run="$4"
    local out_subdir="$5"
    echo ""
    echo "=== exclude_seen seed=${seed} subdir=${out_subdir} ($(date +%H:%M:%S)) ==="
    uv run python scripts/run_efficiency_frontier.py \
        --seed "${seed}" \
        --seen-policy exclude_seen \
        --user-codes-run "${user_codes}" \
        --item-codes-run "${item_codes}" \
        --compat-run "${compat_run}" \
        --out-subdir "${out_subdir}" \
        --M-list "${M_LIST[@]}" \
        --variants "${VARIANTS[@]}" \
        --include-permuted-uidstable-prefix \
        --top-k 10
}

START_TS=$(date +%s)

# 1. content seed=44 exclude_seen
run_one 44 \
    hskmeans_B16-8-8_m5_seed44 \
    hsk_content_B16-8-8_m5_seed44 \
    hsk_user_x_hsk_item_seed44 \
    efficiency_frontier_exclude_seen

# 2-3. louvain seeds 43, 44 exclude_seen
for SEED in 43 44; do
    run_one "${SEED}" \
        "louvain_user_D3_seed${SEED}" \
        "louvain_item_D3_seed${SEED}" \
        "louvain_user_x_louvain_item_seed${SEED}" \
        efficiency_frontier_louvain_exclude_seen
done

# 4-5. n2v seeds 43, 44 exclude_seen
for SEED in 43 44; do
    run_one "${SEED}" \
        "hsk_n2v_user_B16-8-8_m5_seed${SEED}" \
        "hsk_n2v_item_B16-8-8_m5_seed${SEED}" \
        "hsk_n2v_user_x_hsk_n2v_item_seed${SEED}" \
        efficiency_frontier_n2v_exclude_seen
done

echo ""
echo "RESUME DONE: 5 runs in $(( $(date +%s) - START_TS ))s."
