#!/usr/bin/env bash
# Block C+ — re-run 18 Sprint 3 efficiency-frontier sweeps under unified
# seen-policy after fix in run_efficiency_frontier.py (fix_instruction Часть 5).
#
# 3 substrates × 2 policies × 3 seeds = 18 runs. Each writes to its own
# saved/<subdir>/seed{seed}/ that overwrites the legacy Block C contents.
#
# Usage:
#   bash scripts/_run_sprint3_seen_policy_sweep.sh [SEED1 SEED2 ...]
#   bash scripts/_run_sprint3_seen_policy_sweep.sh                   # default 42 43 44
#   SUBSTRATE=content bash scripts/_run_sprint3_seen_policy_sweep.sh # one substrate only
#
# Compatible with Bash 3.2 (macOS default) — no associative arrays.

set -euo pipefail
cd "$(dirname "$0")/.."

SUBSTRATE_FILTER="${SUBSTRATE:-all}"
SEEDS=("$@")
if [[ ${#SEEDS[@]} -eq 0 ]]; then
    SEEDS=(42 43 44)
fi

VARIANTS=(real compat_permuted_user compat_permuted_item compat_random_hash_item compat_random_hash_user)
M_LIST=(50 100 200 500 1000 2000 5000 10000)

if [[ "$SUBSTRATE_FILTER" == "all" ]]; then
    SUBSTRATES=(content louvain n2v)
else
    SUBSTRATES=("$SUBSTRATE_FILTER")
fi

# Resolver: substrate × seed → user_codes_run / item_codes_run / compat_run /
# out_subdir_prefix. Implemented as a function with case for Bash 3.2 compat.
resolve_run_names() {
    local substrate="$1"
    local seed="$2"
    case "$substrate" in
        content)
            USER_CODES_RUN="hskmeans_B16-8-8_m5_seed${seed}"
            ITEM_CODES_RUN="hsk_content_B16-8-8_m5_seed${seed}"
            COMPAT_RUN="hsk_user_x_hsk_item_seed${seed}"
            OUT_SUBDIR_PREFIX="efficiency_frontier"
            ;;
        louvain)
            USER_CODES_RUN="louvain_user_D3_seed${seed}"
            ITEM_CODES_RUN="louvain_item_D3_seed${seed}"
            COMPAT_RUN="louvain_user_x_louvain_item_seed${seed}"
            OUT_SUBDIR_PREFIX="efficiency_frontier_louvain"
            ;;
        n2v)
            USER_CODES_RUN="hsk_n2v_user_B16-8-8_m5_seed${seed}"
            ITEM_CODES_RUN="hsk_n2v_item_B16-8-8_m5_seed${seed}"
            COMPAT_RUN="hsk_n2v_user_x_hsk_n2v_item_seed${seed}"
            OUT_SUBDIR_PREFIX="efficiency_frontier_n2v"
            ;;
        *)
            echo "unknown substrate: $substrate" >&2
            exit 1
            ;;
    esac
}

START_TS=$(date +%s)
total=$(( ${#SUBSTRATES[@]} * 2 * ${#SEEDS[@]} ))
done_count=0

for SUBSTRATE in "${SUBSTRATES[@]}"; do
    for POLICY in keep_seen exclude_seen; do
        for SEED in "${SEEDS[@]}"; do
            done_count=$((done_count + 1))
            resolve_run_names "$SUBSTRATE" "$SEED"
            out_subdir="${OUT_SUBDIR_PREFIX}_${POLICY}"
            elapsed=$(( $(date +%s) - START_TS ))
            echo ""
            echo "=== [${done_count}/${total}] substrate=${SUBSTRATE} policy=${POLICY} seed=${SEED} (elapsed ${elapsed}s) ==="
            uv run python scripts/run_efficiency_frontier.py \
                --seed "${SEED}" \
                --seen-policy "${POLICY}" \
                --user-codes-run "${USER_CODES_RUN}" \
                --item-codes-run "${ITEM_CODES_RUN}" \
                --compat-run "${COMPAT_RUN}" \
                --out-subdir "${out_subdir}" \
                --M-list "${M_LIST[@]}" \
                --variants "${VARIANTS[@]}" \
                --include-permuted-uidstable-prefix \
                --top-k 10
        done
    done
done

echo ""
echo "DONE: ${total} runs in $(( $(date +%s) - START_TS ))s."
