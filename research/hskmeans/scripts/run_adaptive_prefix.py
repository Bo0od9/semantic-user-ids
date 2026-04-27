"""Adaptive prefix-depth retrieval."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections import defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import polars as pl
import torch
from scipy.sparse import csr_matrix

from src.data import (
    ITEM_EMBEDDINGS_PARQUET,
    build_targets,
    load_item_id_map,
    load_popularity,
    load_user_ids,
    resolve_split_parquet,
)
from src.metrics import Ranked, calc_metrics, per_user_primary
from src.retrieval import (
    build_prefix_groups,
    build_user_item_matrix,
    group_count_vector,
    is_self_in_group,
    loo_count_vector,
    top_k_with_tiebreak,
)
from src.sasrec.dataset import load_user_sequences

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

METRIC_NAMES = [f"{m}@{k}" for m in ("recall", "ndcg", "hitrate", "coverage") for k in (10, 100)]
HSKMEANS_CODES_DIR = REPO_ROOT / "research" / "hskmeans" / "artifacts" / "user_codes"
HSKMEANS_SAVED_ROOT = REPO_ROOT / "research" / "hskmeans" / "saved"


def _build_uid_stable_permutation(
    user_ids_by_split: dict[str, np.ndarray], seed: int
) -> dict[int, int]:
    split_sets = {sp: set(int(u) for u in uids) for sp, uids in user_ids_by_split.items()}
    all_uids = sorted(set().union(*split_sets.values()))
    groups: dict[tuple[bool, bool, bool], list[int]] = defaultdict(list)
    for uid in all_uids:
        key = tuple(uid in split_sets[sp] for sp in ("train", "val", "test"))
        groups[key].append(uid)
    rng = np.random.default_rng(seed)
    donor_by_uid: dict[int, int] = {}
    for uids_in_group in groups.values():
        arr = np.asarray(sorted(uids_in_group), dtype=np.int64)
        donors = arr[rng.permutation(arr.shape[0])]
        for uid, donor in zip(arr.tolist(), donors.tolist(), strict=True):
            donor_by_uid[int(uid)] = int(donor)
    return donor_by_uid


def _binarize(M: csr_matrix) -> csr_matrix:
    out = M.copy()
    out.data = (out.data > 0).astype(np.int64)
    out.eliminate_zeros()
    return out


def _ranked_from(uids: np.ndarray, items: np.ndarray, scores: np.ndarray, n_items: int) -> Ranked:
    return Ranked(
        user_ids=torch.from_numpy(uids.astype(np.int64)),
        item_ids=torch.from_numpy(items.astype(np.int64)),
        scores=torch.from_numpy(scores.astype(np.float32)),
        num_item_ids=int(n_items),
    )


def _adaptive_rank(
    uids: np.ndarray,
    split_codes: np.ndarray,
    prefix_groups: list[dict[tuple[int, ...], np.ndarray]],
    M: csr_matrix,
    T_users: int,
    T_items: int,
    k: int,
    fallback_top_k: tuple[np.ndarray, np.ndarray],
    train_uid_to_idx: dict[int, int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-user adaptive depth (3→2→1→fallback) with leave-one-user-out."""
    n_q = uids.shape[0]
    items_out = np.zeros((n_q, k), dtype=np.int64)
    scores_out = np.zeros((n_q, k), dtype=np.float32)
    chosen_depth = np.zeros(n_q, dtype=np.int64)

    cache: dict[
        tuple[int, tuple[int, ...]],
        tuple[np.ndarray, np.ndarray, np.ndarray],
    ] = {}

    def prefix_data(
        d: int, key: tuple[int, ...]
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        ck = (d, key)
        cached = cache.get(ck)
        if cached is None:
            g = prefix_groups[d].get(key, np.empty(0, dtype=np.int64))
            sorted_g = np.sort(g) if g.size > 0 else g
            counts = group_count_vector(g, M)
            cached = (g, sorted_g, counts)
            cache[ck] = cached
        return cached

    for i in range(n_q):
        self_idx = train_uid_to_idx.get(int(uids[i]))
        decided = False
        for d in (3, 2, 1):
            key = tuple(int(x) for x in split_codes[i, :d])
            g, sorted_g, counts = prefix_data(d, key)
            if g.size == 0:
                continue
            in_group = is_self_in_group(self_idx, sorted_g)
            eff_size = int(g.size - (1 if in_group else 0))
            if eff_size < T_users:
                continue
            loo_counts = loo_count_vector(counts, sorted_g, self_idx, M)
            eff_nnz = int((loo_counts > 0).sum())
            if eff_nnz < T_items:
                continue
            it, sc = top_k_with_tiebreak(loo_counts, k)
            items_out[i] = it
            scores_out[i] = sc.astype(np.float32)
            chosen_depth[i] = d
            decided = True
            break
        if not decided:
            items_out[i] = fallback_top_k[0]
            scores_out[i] = fallback_top_k[1]
            chosen_depth[i] = 0
    return items_out, scores_out, chosen_depth


def _flatten_metrics(metrics: dict[str, dict[int, float]]) -> dict[str, float]:
    out: dict[str, float] = {}
    for name, per_k in metrics.items():
        for k, v in per_k.items():
            out[f"{name}@{k}"] = float(v)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--branching-tag", default="16-8-8")
    parser.add_argument("--min-cluster-size", type=int, default=5)
    parser.add_argument("--split-set", default="full")
    parser.add_argument("--top-k", type=int, default=100)
    parser.add_argument(
        "--code-variant",
        choices=["real", "permuted_uidstable"],
        default="real",
    )
    parser.add_argument("--permute-seed", type=int, default=None)
    parser.add_argument(
        "--T-users-grid", type=int, nargs="+", default=[5, 10, 20, 50],
        help="Минимальный размер prefix-группы (по числу train-юзеров)",
    )
    parser.add_argument(
        "--T-items-grid", type=int, nargs="+", default=[20, 50, 100],
        help="Минимальное число различных items в группе (group_item_nnz)",
    )
    args = parser.parse_args()

    hsk_run = f"hskmeans_B{args.branching_tag}_m{args.min_cluster_size}_seed{args.seed}"
    hsk_dir = HSKMEANS_CODES_DIR / hsk_run
    assert hsk_dir.exists(), f"hsk-means codes not found: {hsk_dir}"
    logger.info(f"hsk-means run: {hsk_run}")

    item_map = load_item_id_map()
    n_items = item_map.n_items

    train_seqs = load_user_sequences(
        [resolve_split_parquet(args.split_set, "train")], item_map
    )
    train_uids_sorted = np.asarray(sorted(train_seqs.keys()), dtype=np.int64)
    M_listens = build_user_item_matrix(train_seqs, train_uids_sorted, n_items)
    M_distinct = _binarize(M_listens)

    pop_listens = load_popularity(ITEM_EMBEDDINGS_PARQUET, item_map).cpu().numpy().astype(np.int64)
    distinct_pop = np.asarray(M_distinct.sum(axis=0)).flatten().astype(np.int64)
    fallback_listens = top_k_with_tiebreak(pop_listens, k=args.top_k)
    fallback_distinct = top_k_with_tiebreak(distinct_pop, k=args.top_k)

    train_codes = np.load(hsk_dir / "train_codes.npy").astype(np.int64)
    train_codes_uids = np.load(hsk_dir / "train_user_ids.npy").astype(np.int64)
    assert np.array_equal(train_codes_uids, train_uids_sorted)

    raw_split_codes: dict[str, np.ndarray] = {}
    raw_split_uids: dict[str, np.ndarray] = {}
    for sp in ("val", "test"):
        raw_split_codes[sp] = np.load(hsk_dir / f"{sp}_codes.npy").astype(np.int64)
        raw_split_uids[sp] = np.load(hsk_dir / f"{sp}_user_ids.npy").astype(np.int64)

    donor_map: dict[int, int] | None = None
    if args.code_variant == "permuted_uidstable":
        permute_seed = args.permute_seed if args.permute_seed is not None else args.seed
        donor_map = _build_uid_stable_permutation(
            {
                "train": train_codes_uids,
                "val": raw_split_uids["val"],
                "test": raw_split_uids["test"],
            },
            seed=permute_seed,
        )
        train_code_by_uid = {int(uid): train_codes[i] for i, uid in enumerate(train_codes_uids)}
        train_codes = np.stack(
            [train_code_by_uid[donor_map[int(uid)]] for uid in train_codes_uids], axis=0
        )
        for sp in ("val", "test"):
            sp_uids = raw_split_uids[sp]
            sp_code_by_uid = {int(uid): raw_split_codes[sp][i] for i, uid in enumerate(sp_uids)}
            raw_split_codes[sp] = np.stack(
                [sp_code_by_uid[donor_map[int(uid)]] for uid in sp_uids], axis=0
            )
        logger.info(f"applied permuted_uidstable: permute_seed={permute_seed}")

    prefix_groups = build_prefix_groups(train_codes, train_uids_sorted)
    train_uid_to_idx = {int(uid): i for i, uid in enumerate(train_uids_sorted)}

    eval_data: dict[str, dict[str, np.ndarray | object]] = {}
    for split in ("val", "test"):
        uids = load_user_ids(args.split_set, split).cpu().numpy().astype(np.int64)
        targets = build_targets(args.split_set, split, item_map, device="cpu")
        split_codes = raw_split_codes[split]
        split_code_uids = raw_split_uids[split]
        assert np.array_equal(split_code_uids, uids)
        eval_data[split] = {"uids": uids, "targets": targets, "codes": split_codes}

    suffix = "" if args.code_variant == "real" else f"_{args.code_variant}"
    out_root = HSKMEANS_SAVED_ROOT / f"adaptive_prefix_seed{args.seed}{suffix}"
    out_root.mkdir(parents=True, exist_ok=True)

    sweep_rows: list[dict[str, object]] = []
    best_val_ndcg = -1.0
    best_cfg: tuple[int, int] | None = None

    M_distinct_csr = M_distinct
    fallback = fallback_distinct

    for T_u in args.T_users_grid:
        for T_i in args.T_items_grid:
            for split in ("val", "test"):
                uids = eval_data[split]["uids"]  # type: ignore[index]
                targets = eval_data[split]["targets"]  # type: ignore[index]
                split_codes = eval_data[split]["codes"]  # type: ignore[index]

                items, scores, depths = _adaptive_rank(
                    uids, split_codes, prefix_groups, M_distinct_csr,
                    T_users=T_u, T_items=T_i, k=args.top_k,
                    fallback_top_k=fallback,
                    train_uid_to_idx=train_uid_to_idx,
                )
                ranked = _ranked_from(uids, items, scores, n_items)
                metrics = calc_metrics(ranked, targets, METRIC_NAMES, show_progress=False)
                flat = _flatten_metrics(metrics)
                depth_hist = {int(d): int((depths == d).sum()) for d in (0, 1, 2, 3)}
                row = {
                    "T_users": T_u,
                    "T_items": T_i,
                    "split": split,
                    "depth0_n": depth_hist[0],
                    "depth1_n": depth_hist[1],
                    "depth2_n": depth_hist[2],
                    "depth3_n": depth_hist[3],
                    **{m: flat[m] for m in METRIC_NAMES},
                }
                sweep_rows.append(row)
                if split == "val" and flat["ndcg@10"] > best_val_ndcg:
                    best_val_ndcg = flat["ndcg@10"]
                    best_cfg = (T_u, T_i)
                logger.info(
                    f"  T_u={T_u} T_i={T_i} {split}: ndcg@10={flat['ndcg@10']:.4f} "
                    f"recall@10={flat['recall@10']:.4f} cov@100={flat['coverage@100']:.5f} "
                    f"d3={depth_hist[3]} d2={depth_hist[2]} d1={depth_hist[1]} d0={depth_hist[0]}"
                )

    sweep_df = pl.DataFrame(sweep_rows)
    sweep_df.write_csv(out_root / "sweep.csv")

    if best_cfg is None:
        logger.error("no best config found")
        return
    T_u, T_i = best_cfg
    logger.info(f"best on val: T_users={T_u}, T_items={T_i} → ndcg@10={best_val_ndcg:.4f}")
    per_user_rows: list[dict[str, object]] = []
    for split in ("val", "test"):
        uids = eval_data[split]["uids"]  # type: ignore[index]
        targets = eval_data[split]["targets"]  # type: ignore[index]
        split_codes = eval_data[split]["codes"]  # type: ignore[index]
        items, scores, depths = _adaptive_rank(
            uids, split_codes, prefix_groups, M_distinct_csr,
            T_users=T_u, T_items=T_i, k=args.top_k,
            fallback_top_k=fallback,
            train_uid_to_idx=train_uid_to_idx,
        )
        ranked = _ranked_from(uids, items, scores, n_items)
        pu = per_user_primary(ranked, targets, k=10)
        for uid, r, n, d in zip(
            pu["user_ids"].cpu().numpy().tolist(),
            pu["recall"].cpu().numpy().tolist(),
            pu["ndcg"].cpu().numpy().tolist(),
            depths.tolist(),
            strict=True,
        ):
            per_user_rows.append({
                "split": split,
                "uid": int(uid),
                "recall@10": float(r),
                "ndcg@10": float(n),
                "depth": int(d),
            })
    pl.DataFrame(per_user_rows).write_parquet(out_root / "per_user.parquet")

    cfg_dump = vars(args).copy()
    cfg_dump["best_val_T_users"] = T_u
    cfg_dump["best_val_T_items"] = T_i
    cfg_dump["best_val_ndcg10"] = best_val_ndcg
    with open(out_root / "config.json", "w", encoding="utf-8") as f:
        json.dump(cfg_dump, f, indent=2)
    logger.info(f"DONE → {out_root}")


if __name__ == "__main__":
    main()
