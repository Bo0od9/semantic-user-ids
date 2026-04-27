"""Group-popularity recommendations on top of HSK-Means user IDs."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import polars as pl
import torch
from scipy.sparse import csr_matrix

from src.data import (
    ITEM_EMBEDDINGS_PARQUET,
    USER_VECTORS_DIR,
    build_targets,
    load_item_id_map,
    load_popularity,
    load_user_ids,
    resolve_split_parquet,
)
from src.metrics import Ranked, Targets, calc_metrics, per_user_primary
from src.retrieval import (
    PrefixLOORanker,
    build_prefix_groups,
    build_user_item_matrix,
    group_count_vector,
    is_self_in_group,
    knn_neighbors,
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

METRIC_NAMES = [
    f"{m}@{k}"
    for m in ("recall", "ndcg", "hitrate", "coverage")
    for k in (10, 100)
]

HSKMEANS_CODES_DIR = REPO_ROOT / "research" / "hskmeans" / "artifacts" / "user_codes"
HSKMEANS_SAVED_ROOT = REPO_ROOT / "research" / "hskmeans" / "saved"




@dataclass
class Variant:
    name: str
    mode: str
    aggregation: str
    prefix_depth: int | None = None
    n_neighbors: int | None = None
    alpha: float | None = None


def _ranked_from(
    user_ids: np.ndarray,
    items: np.ndarray,
    scores: np.ndarray,
    n_items: int,
) -> Ranked:
    return Ranked(
        user_ids=torch.from_numpy(user_ids.astype(np.int64)),
        item_ids=torch.from_numpy(items.astype(np.int64)),
        scores=torch.from_numpy(scores.astype(np.float32)),
        num_item_ids=int(n_items),
    )


def _top_k_by_group(
    group_train_indices: np.ndarray,
    M: csr_matrix,
    k: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Top-K items inside a group plus lexicographic fallback by global popularity."""
    if group_train_indices.size == 0:
        zeros = np.zeros(M.shape[1], dtype=np.int64)
        return top_k_with_tiebreak(zeros, k)
    counts = np.asarray(M[group_train_indices].sum(axis=0)).flatten()
    return top_k_with_tiebreak(counts, k)


def _rank_prefix(
    uids: np.ndarray,
    split_codes: np.ndarray,
    prefix_groups: list[dict[tuple[int, ...], np.ndarray]],
    M: csr_matrix,
    depth: int,
    k: int,
    fallback_top_k: tuple[np.ndarray, np.ndarray],
    train_uid_to_idx: dict[int, int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fixed-depth prefix ranker with leave-one-user-out."""
    ranker = PrefixLOORanker(
        prefix_groups, M=M, M_distinct=None, train_uid_to_idx=train_uid_to_idx,
    )
    return ranker.rank(uids, split_codes, depth=depth, k=k, fallback=fallback_top_k)


def _rank_knn(
    uids: np.ndarray,
    z_query: np.ndarray,
    z_train: np.ndarray,
    train_uids_sorted: np.ndarray,
    M: csr_matrix,
    n_neighbors: int,
    k: int,
    fallback_top_k: tuple[np.ndarray, np.ndarray],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    neigh = knn_neighbors(
        query_vecs=z_query,
        train_vecs=z_train,
        k=n_neighbors,
        query_user_ids=uids,
        train_user_ids=train_uids_sorted,
        exclude_self=True,
    )
    n_q = uids.shape[0]
    items = np.zeros((n_q, k), dtype=np.int64)
    scores = np.zeros((n_q, k), dtype=np.float32)
    sizes = np.zeros(n_q, dtype=np.int64)
    for i in range(n_q):
        g = neigh[i]
        if g.size == 0:
            items[i] = fallback_top_k[0]
            scores[i] = fallback_top_k[1]
            sizes[i] = 0
            continue
        sizes[i] = g.size
        it, sc = _top_k_by_group(g, M, k)
        items[i] = it
        scores[i] = sc
    return items, scores, sizes


def _rank_blend(
    uids: np.ndarray,
    split_codes: np.ndarray,
    prefix_groups: list[dict[tuple[int, ...], np.ndarray]],
    M: csr_matrix,
    depth: int,
    alpha: float,
    global_counts: np.ndarray,
    k: int,
    train_uid_to_idx: dict[int, int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Blend score = α · group_pop_norm + (1−α) · global_pop_norm with LOO."""
    assert 0.0 <= alpha <= 1.0
    n_q = uids.shape[0]
    n_items = M.shape[1]
    items = np.zeros((n_q, k), dtype=np.int64)
    scores = np.zeros((n_q, k), dtype=np.float32)
    group_sizes = np.zeros(n_q, dtype=np.int64)

    gl_max = float(global_counts.max()) if global_counts.max() > 0 else 1.0
    global_norm = global_counts.astype(np.float64) / gl_max

    cache: dict[tuple[int, ...], tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for i in range(n_q):
        key = tuple(int(x) for x in split_codes[i, :depth])
        cached = cache.get(key)
        if cached is None:
            g = prefix_groups[depth].get(key, np.empty(0, dtype=np.int64))
            sorted_g = np.sort(g) if g.size > 0 else g
            counts = group_count_vector(g, M)
            cached = (g, sorted_g, counts)
            cache[key] = cached
        g, sorted_g, counts = cached
        self_idx = train_uid_to_idx.get(int(uids[i]))
        loo_counts = loo_count_vector(counts, sorted_g, self_idx, M)
        in_group = is_self_in_group(self_idx, sorted_g)
        group_sizes[i] = int(g.size - (1 if in_group else 0))

        g_max = float(loo_counts.max()) if loo_counts.max() > 0 else 1.0
        score = alpha * (loo_counts / g_max) + (1.0 - alpha) * global_norm
        order = np.lexsort((np.arange(n_items, dtype=np.int64), -score))
        top_idx = order[:k]
        items[i] = top_idx
        scores[i] = score[top_idx].astype(np.float32)
    return items, scores, group_sizes




def _flatten_metrics(metrics: dict[str, dict[int, float]]) -> dict[str, float]:
    flat: dict[str, float] = {}
    for name, per_k in metrics.items():
        for k, v in per_k.items():
            flat[f"{name}@{k}"] = float(v)
    return flat


def _build_uid_stable_permutation(
    user_ids_by_split: dict[str, np.ndarray],
    seed: int,
) -> dict[int, int]:
    """uid → donor_uid map; donor preserves the same split-membership pattern."""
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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--branching-tag", default="16-8-8")
    parser.add_argument("--min-cluster-size", type=int, default=5)
    parser.add_argument("--source-run", default="sasrec_content_seed42_mean")
    parser.add_argument("--split-set", default="full")
    parser.add_argument("--top-k", type=int, default=100)
    parser.add_argument(
        "--knn-n",
        type=int,
        nargs="+",
        default=[50, 200, 500],
        help="число соседей для knn-вариантов",
    )
    parser.add_argument(
        "--blend-alpha",
        type=float,
        nargs="+",
        default=[0.25, 0.5, 0.75],
        help="веса blend (для prefix-2 и prefix-3)",
    )
    parser.add_argument(
        "--code-variant",
        choices=["real", "permuted_uidstable"],
        default="real",
        help="real — оригинальные коды; permuted_uidstable — uid→donor permutation, "
             "одинаковый донор для всех сплитов одной membership-группы.",
    )
    parser.add_argument(
        "--permute-seed",
        type=int,
        default=None,
        help="Seed для построения permutation map (default: --seed).",
    )
    parser.add_argument(
        "--run-name",
        default=None,
        help="Override hsk-means run name (codes_dir + output suffix).",
    )
    parser.add_argument(
        "--out-tag",
        default=None,
        help="Override output dir tag (e.g. 'id' → neighbor_popularity_id_seed{seed}).",
    )
    args = parser.parse_args()

    if args.run_name is not None:
        hsk_run = args.run_name
    else:
        hsk_run = f"hskmeans_B{args.branching_tag}_m{args.min_cluster_size}_seed{args.seed}"
    hsk_dir = HSKMEANS_CODES_DIR / hsk_run
    assert hsk_dir.exists(), f"hsk-means codes not found: {hsk_dir}"
    logger.info(f"hsk-means run: {hsk_run}")

    item_map = load_item_id_map()
    n_items = item_map.n_items
    logger.info(f"catalog: n_items={n_items}")

    train_seqs = load_user_sequences(
        [resolve_split_parquet(args.split_set, "train")], item_map
    )
    train_uids_sorted = np.asarray(sorted(train_seqs.keys()), dtype=np.int64)
    M_listens = build_user_item_matrix(train_seqs, train_uids_sorted, n_items)
    M_distinct = _binarize(M_listens)
    logger.info(
        f"M_listens: shape={M_listens.shape}, nnz={M_listens.nnz}; "
        f"M_distinct: nnz={M_distinct.nnz}"
    )

    pop_raw = load_popularity(ITEM_EMBEDDINGS_PARQUET, item_map).cpu().numpy().astype(np.int64)
    fallback_listens = top_k_with_tiebreak(pop_raw, k=args.top_k)
    distinct_pop = np.asarray(M_distinct.sum(axis=0)).flatten().astype(np.int64)
    fallback_distinct = top_k_with_tiebreak(distinct_pop, k=args.top_k)
    logger.info(
        f"global pop: listens max={int(pop_raw.max())}, "
        f"distinct listeners max={int(distinct_pop.max())}"
    )

    train_codes = np.load(hsk_dir / "train_codes.npy").astype(np.int64)
    train_codes_uids = np.load(hsk_dir / "train_user_ids.npy").astype(np.int64)
    assert np.array_equal(train_codes_uids, train_uids_sorted), "hsk-means train uid mismatch"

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
            split_uids_sp = raw_split_uids[sp]
            sp_code_by_uid = {int(uid): raw_split_codes[sp][i] for i, uid in enumerate(split_uids_sp)}
            raw_split_codes[sp] = np.stack(
                [sp_code_by_uid[donor_map[int(uid)]] for uid in split_uids_sp], axis=0
            )
        logger.info(
            f"applied permuted_uidstable: permute_seed={permute_seed}, "
            f"donors={len(donor_map)}"
        )

    prefix_groups = build_prefix_groups(train_codes, train_uids_sorted)
    train_uid_to_idx = {int(uid): i for i, uid in enumerate(train_uids_sorted)}
    for d in (1, 2, 3):
        sizes = np.asarray([g.size for g in prefix_groups[d].values()])
        logger.info(
            f"prefix-{d}: {len(prefix_groups[d])} групп; "
            f"size mean={sizes.mean():.1f}, min={sizes.min()}, max={sizes.max()}"
        )

    src_dir = USER_VECTORS_DIR / args.source_run
    z_train = np.load(src_dir / "train_vecs.npy").astype(np.float32)
    assert np.array_equal(np.load(src_dir / "train_user_ids.npy").astype(np.int64),
                          train_uids_sorted)

    eval_data: dict[str, dict[str, object]] = {}
    for split in ("val", "test"):
        uids = load_user_ids(args.split_set, split).cpu().numpy().astype(np.int64)
        targets = build_targets(args.split_set, split, item_map, device="cpu")
        split_codes = raw_split_codes[split]
        split_code_uids = raw_split_uids[split]
        assert np.array_equal(split_code_uids, uids), f"{split}: code uids mismatch"
        z_q = np.load(src_dir / f"{split}_vecs.npy").astype(np.float32)
        eval_data[split] = {
            "uids": uids,
            "targets": targets,
            "codes": split_codes,
            "z": z_q,
        }
        logger.info(f"{split}: n_query={uids.shape[0]}")

    variants: list[Variant] = []
    for agg in ("listens", "distinct"):
        for d in (1, 2, 3):
            variants.append(Variant(f"prefix{d}_{agg}", "prefix", agg, prefix_depth=d))
        for n in args.knn_n:
            variants.append(Variant(f"knn{n}_{agg}", "knn", agg, n_neighbors=n))
        for d in (2, 3):
            for a in args.blend_alpha:
                variants.append(
                    Variant(
                        f"blend_prefix{d}_a{a:.2f}_{agg}",
                        "blend",
                        agg,
                        prefix_depth=d,
                        alpha=a,
                    )
                )
    variants.append(Variant("mostpop_listens", "global", "listens"))
    variants.append(Variant("mostpop_distinct", "global", "distinct"))

    logger.info(f"variants: {len(variants)} ")

    suffix = "" if args.code_variant == "real" else f"_{args.code_variant}"
    out_tag = f"_{args.out_tag}" if args.out_tag else ""
    out_root = HSKMEANS_SAVED_ROOT / f"neighbor_popularity{out_tag}_seed{args.seed}{suffix}"
    out_root.mkdir(parents=True, exist_ok=True)
    summary_rows: list[dict[str, object]] = []
    per_user_rows: list[dict[str, object]] = []

    for var in variants:
        logger.info(f"--- variant {var.name} ---")
        M = M_listens if var.aggregation == "listens" else M_distinct
        fallback = fallback_listens if var.aggregation == "listens" else fallback_distinct
        global_counts = pop_raw if var.aggregation == "listens" else distinct_pop

        per_variant_metrics: dict[str, dict[str, dict[int, float]]] = {}
        per_variant_extra: dict[str, dict[str, float]] = {}

        for split in ("val", "test"):
            uids = eval_data[split]["uids"]  # type: ignore[index]
            targets = eval_data[split]["targets"]  # type: ignore[index]
            split_codes = eval_data[split]["codes"]  # type: ignore[index]
            z_q = eval_data[split]["z"]  # type: ignore[index]

            if var.mode == "prefix":
                items, scores, group_sizes = _rank_prefix(
                    uids, split_codes, prefix_groups, M,
                    depth=int(var.prefix_depth), k=args.top_k,
                    fallback_top_k=fallback,
                    train_uid_to_idx=train_uid_to_idx,
                )
                fb_frac = float((group_sizes == 0).mean())
                mean_size = float(group_sizes[group_sizes > 0].mean()) if (group_sizes > 0).any() else 0.0
            elif var.mode == "knn":
                items, scores, group_sizes = _rank_knn(
                    uids, z_q, z_train, train_uids_sorted, M,
                    n_neighbors=int(var.n_neighbors), k=args.top_k,
                    fallback_top_k=fallback,
                )
                fb_frac = float((group_sizes == 0).mean())
                mean_size = float(group_sizes.mean())
            elif var.mode == "blend":
                items, scores, group_sizes = _rank_blend(
                    uids, split_codes, prefix_groups, M,
                    depth=int(var.prefix_depth), alpha=float(var.alpha),
                    global_counts=global_counts, k=args.top_k,
                    train_uid_to_idx=train_uid_to_idx,
                )
                fb_frac = 0.0
                mean_size = float(group_sizes[group_sizes > 0].mean()) if (group_sizes > 0).any() else 0.0
            elif var.mode == "global":
                n_q = uids.shape[0]
                items = np.tile(fallback[0], (n_q, 1))
                scores = np.tile(fallback[1], (n_q, 1))
                fb_frac = 1.0
                mean_size = float(train_uids_sorted.shape[0])
            else:
                raise ValueError(var.mode)

            ranked = _ranked_from(uids, items, scores, n_items)
            metrics = calc_metrics(ranked, targets, METRIC_NAMES, show_progress=False)
            per_variant_metrics[split] = {
                k_: {int(kk): float(vv) for kk, vv in per.items()}
                for k_, per in metrics.items()
            }
            per_variant_extra[split] = {
                "empty_group_fraction": fb_frac,
                "mean_group_size": mean_size,
            }

            pu = per_user_primary(ranked, targets, k=10)
            uids_pu = pu["user_ids"].cpu().numpy()
            recall_pu = pu["recall"].cpu().numpy()
            ndcg_pu = pu["ndcg"].cpu().numpy()
            for uid, r, n in zip(uids_pu.tolist(), recall_pu.tolist(), ndcg_pu.tolist(), strict=True):
                per_user_rows.append({
                    "variant": var.name,
                    "split": split,
                    "uid": int(uid),
                    "recall@10": float(r),
                    "ndcg@10": float(n),
                })

            flat = _flatten_metrics(metrics)
            logger.info(
                f"  {split}: recall@10={flat['recall@10']:.4f} ndcg@10={flat['ndcg@10']:.4f} "
                f"hitrate@10={flat['hitrate@10']:.4f} cov@100={flat['coverage@100']:.5f} "
                f"fb={fb_frac:.3f} size={mean_size:.1f}"
            )

            summary_rows.append({
                "variant": var.name,
                "mode": var.mode,
                "aggregation": var.aggregation,
                "prefix_depth": var.prefix_depth if var.prefix_depth is not None else -1,
                "n_neighbors": var.n_neighbors if var.n_neighbors is not None else -1,
                "alpha": var.alpha if var.alpha is not None else -1.0,
                "split": split,
                "recall@10": flat["recall@10"],
                "recall@100": flat["recall@100"],
                "ndcg@10": flat["ndcg@10"],
                "ndcg@100": flat["ndcg@100"],
                "hitrate@10": flat["hitrate@10"],
                "hitrate@100": flat["hitrate@100"],
                "coverage@10": flat["coverage@10"],
                "coverage@100": flat["coverage@100"],
                "empty_group_fraction": fb_frac,
                "mean_group_size": mean_size,
            })

        vdir = out_root / var.name
        vdir.mkdir(parents=True, exist_ok=True)
        with open(vdir / "metrics.json", "w", encoding="utf-8") as f:
            json.dump(
                {
                    "variant": var.__dict__,
                    "metrics": per_variant_metrics,
                    "group_stats": per_variant_extra,
                },
                f,
                indent=2,
                ensure_ascii=False,
            )

    pl.DataFrame(summary_rows).write_csv(out_root / "summary.csv")
    pl.DataFrame(per_user_rows).write_parquet(out_root / "per_user.parquet")
    cfg_dump = vars(args).copy()
    cfg_dump["code_variant"] = args.code_variant
    cfg_dump["permute_seed"] = args.permute_seed if args.permute_seed is not None else args.seed
    cfg_dump["donor_map_size"] = len(donor_map) if donor_map is not None else 0
    with open(out_root / "config.json", "w", encoding="utf-8") as f:
        json.dump(cfg_dump, f, indent=2)
    logger.info(f"DONE. outputs → {out_root}")


def _binarize(M: csr_matrix) -> csr_matrix:
    out = M.copy()
    out.data = (out.data > 0).astype(np.int64)
    out.eliminate_zeros()
    return out


if __name__ == "__main__":
    main()
