"""P2 — true cold-start / short-prefix retrieval."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections import defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import polars as pl
import torch
from scipy.sparse import csr_matrix

from src.data import (
    SAVED_DIR,
    USER_VECTORS_DIR,
    build_targets,
    load_item_id_map,
    load_user_ids,
    resolve_split_parquet,
)
from src.metrics import Ranked, calc_metrics, per_user_primary
from src.retrieval import (
    PrefixLOORanker,
    build_prefix_groups,
    build_user_item_matrix,
    knn_neighbors,
    top_k_with_tiebreak,
)
from src.sasrec.dataset import load_user_sequences

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

SHORT_USER_VECTORS_DIR = USER_VECTORS_DIR / "short_prefix"
HSKMEANS_SHORT_CODES_DIR = (
    REPO_ROOT / "research" / "hskmeans" / "artifacts" / "user_codes" / "short_prefix"
)
OUT_ROOT = SAVED_DIR / "short_prefix_retrieval"

DEFAULT_N_LIST = (1, 5, 10, 25, 50)
DEFAULT_KNN_NEIGHBORS = 50

METRIC_NAMES = [f"{m}@{k}" for m in ("recall", "ndcg", "hitrate", "coverage") for k in (10,)]




def _binarize(M: csr_matrix) -> csr_matrix:
    out = M.copy()
    out.data = (out.data > 0).astype(np.int64)
    out.eliminate_zeros()
    return out


def _build_uid_stable_permutation(
    user_ids_by_split: dict[str, np.ndarray],
    seed: int,
) -> dict[int, int]:
    """Mirror of the helper in ``run_candidate_generation.py`` and ``train_weak.py``."""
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


def _ranked_from(uids: np.ndarray, items: np.ndarray, scores: np.ndarray, n_items: int) -> Ranked:
    return Ranked(
        user_ids=torch.from_numpy(uids.astype(np.int64)),
        item_ids=torch.from_numpy(items.astype(np.int64)),
        scores=torch.from_numpy(scores.astype(np.float32)),
        num_item_ids=int(n_items),
    )


def _rank_prefix(
    uids: np.ndarray,
    split_codes: np.ndarray,
    prefix_groups: list[dict[tuple[int, ...], np.ndarray]],
    M_distinct: csr_matrix,
    depth: int,
    k: int,
    fallback: tuple[np.ndarray, np.ndarray],
    train_uid_to_idx: dict[int, int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-query top-K with leave-one-user-out subtract."""
    ranker = PrefixLOORanker(
        prefix_groups, M=M_distinct, M_distinct=None,
        train_uid_to_idx=train_uid_to_idx,
    )
    return ranker.rank(uids, split_codes, depth=depth, k=k, fallback=fallback)


def _top_k_by_group(
    group_train_indices: np.ndarray,
    M_distinct: csr_matrix,
    k: int,
    fallback: tuple[np.ndarray, np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    """Sum CSR rows of the group → top-K items with tie-break."""
    if group_train_indices.size == 0:
        return fallback
    counts = np.asarray(M_distinct[group_train_indices].sum(axis=0)).flatten()
    if counts.sum() == 0:
        return fallback
    return top_k_with_tiebreak(counts, k)


def _rank_knn(
    z_query: np.ndarray,
    z_train: np.ndarray,
    train_uids_sorted: np.ndarray,
    query_uids: np.ndarray,
    n_neighbors: int,
    M_distinct: csr_matrix,
    k: int,
    fallback: tuple[np.ndarray, np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    """kNN by query ``z_query`` then aggregate distinct-pop top-K in the neighbour group."""
    if z_query.shape[0] == 0:
        return np.empty((0, k), dtype=np.int64), np.empty((0, k), dtype=np.float32)
    neigh = knn_neighbors(
        query_vecs=z_query,
        train_vecs=z_train,
        k=n_neighbors,
        query_user_ids=query_uids,
        train_user_ids=train_uids_sorted,
        exclude_self=True,
    )
    n_q = query_uids.shape[0]
    items = np.zeros((n_q, k), dtype=np.int64)
    scores = np.zeros((n_q, k), dtype=np.float32)
    for i in range(n_q):
        it, sc = _top_k_by_group(neigh[i], M_distinct, k, fallback)
        items[i] = it
        scores[i] = sc
    return items, scores


def _rank_dot_full_catalog(
    z_query: np.ndarray,
    item_matrix: np.ndarray,
    k: int,
    batch: int = 256,
    buffer: int = 200,
) -> tuple[np.ndarray, np.ndarray]:
    """Full-catalog dot product ``score(u, i) = z_u @ I_i``; tie-break by item_id ascending."""
    n_q = z_query.shape[0]
    n_items = item_matrix.shape[0]
    items = np.zeros((n_q, k), dtype=np.int64)
    scores = np.zeros((n_q, k), dtype=np.float32)
    if n_q == 0:
        return items, scores
    Wt = item_matrix.astype(np.float32)
    K = min(k + buffer, n_items)
    for s in range(0, n_q, batch):
        e = min(s + batch, n_q)
        z = z_query[s:e].astype(np.float32)
        sc = z @ Wt.T
        if K < n_items:
            part = np.argpartition(-sc, kth=K - 1, axis=1)[:, :K]
        else:
            part = np.tile(np.arange(n_items)[None, :], (e - s, 1))
        rows = np.arange(part.shape[0])[:, None]
        sub_sc = sc[rows, part]
        sub_ids = part.astype(np.int64)
        order_id = np.argsort(sub_ids, axis=1, kind="stable")
        ord_sc = np.take_along_axis(sub_sc, order_id, axis=1)
        ord_ids = np.take_along_axis(sub_ids, order_id, axis=1)
        order_sc = np.argsort(-ord_sc, axis=1, kind="stable")
        sorted_sc = np.take_along_axis(ord_sc, order_sc, axis=1)
        sorted_ids = np.take_along_axis(ord_ids, order_sc, axis=1)
        items[s:e] = sorted_ids[:, :k]
        scores[s:e] = sorted_sc[:, :k].astype(np.float32)
    return items, scores




def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--content-seed", type=int, default=42,
        help="seed для SASRec-Content; фиксирован, потому что HSK обучен на "
             "sasrec_content_seed42_mean.",
    )
    parser.add_argument("--n-list", type=int, nargs="+", default=list(DEFAULT_N_LIST))
    parser.add_argument("--branching-tag", default="16-8-8")
    parser.add_argument("--min-cluster-size", type=int, default=5)
    parser.add_argument("--source-run", default="sasrec_content_seed42_mean",
                        help="run_name SASRec-Content для z_u^content_train (kNN)")
    parser.add_argument("--split-set", default="full")
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--knn-neighbors", type=int, default=DEFAULT_KNN_NEIGHBORS)
    parser.add_argument(
        "--code-variant",
        choices=["real", "permuted_uidstable"],
        default="real",
    )
    parser.add_argument("--permute-seed", type=int, default=None)
    args = parser.parse_args()

    item_map = load_item_id_map()
    n_items = item_map.n_items
    logger.info(f"catalog: n_items={n_items}")

    train_seqs = load_user_sequences(
        [resolve_split_parquet(args.split_set, "train")], item_map
    )
    train_uids_sorted = np.asarray(sorted(train_seqs.keys()), dtype=np.int64)
    M_listens = build_user_item_matrix(train_seqs, train_uids_sorted, n_items)
    M_distinct = _binarize(M_listens)
    distinct_pop = np.asarray(M_distinct.sum(axis=0)).flatten().astype(np.int64)
    fallback = top_k_with_tiebreak(distinct_pop, k=args.top_k)
    logger.info(f"train uids: {train_uids_sorted.shape[0]}, distinct_pop max={int(distinct_pop.max())}")

    hsk_run = f"hskmeans_B{args.branching_tag}_m{args.min_cluster_size}_seed{args.seed}"
    hsk_train_dir = (
        REPO_ROOT / "research" / "hskmeans" / "artifacts" / "user_codes" / hsk_run
    )
    assert hsk_train_dir.exists(), f"missing HSK train codes: {hsk_train_dir}"
    train_codes = np.load(hsk_train_dir / "train_codes.npy").astype(np.int64)
    train_codes_uids = np.load(hsk_train_dir / "train_user_ids.npy").astype(np.int64)
    assert np.array_equal(train_codes_uids, train_uids_sorted), "HSK train uid mismatch"

    src_dir = USER_VECTORS_DIR / args.source_run
    z_content_train = np.load(src_dir / "train_vecs.npy").astype(np.float32)
    src_train_uids = np.load(src_dir / "train_user_ids.npy").astype(np.int64)
    assert np.array_equal(src_train_uids, train_uids_sorted), \
        "source-run train uids must match cohort"

    raw_train_codes = train_codes.copy()
    raw_short_codes_per_n: dict[int, dict[str, np.ndarray]] = {}
    raw_short_uids_per_n: dict[int, dict[str, np.ndarray]] = {}
    short_z_content: dict[int, dict[str, np.ndarray]] = {}
    short_z_id: dict[int, dict[str, np.ndarray]] = {}

    for n in args.n_list:
        content_dir = SHORT_USER_VECTORS_DIR / f"sasrec_content_seed{args.content_seed}_n{n}"
        id_dir = SHORT_USER_VECTORS_DIR / f"sasrec_id_seed{args.seed}_n{n}"
        hsk_short_dir = HSKMEANS_SHORT_CODES_DIR / f"{hsk_run}_n{n}"
        assert content_dir.exists(), f"missing {content_dir}; build_short_prefix_vectors first"
        assert id_dir.exists(), f"missing {id_dir}"
        assert hsk_short_dir.exists(), f"missing {hsk_short_dir}"

        raw_short_codes_per_n[n] = {}
        raw_short_uids_per_n[n] = {}
        short_z_content[n] = {}
        short_z_id[n] = {}
        for sp in ("val", "test"):
            raw_short_uids_per_n[n][sp] = np.load(hsk_short_dir / f"{sp}_user_ids.npy").astype(np.int64)
            raw_short_codes_per_n[n][sp] = np.load(hsk_short_dir / f"{sp}_codes.npy").astype(np.int64)
            short_z_content[n][sp] = np.load(content_dir / f"{sp}_vecs.npy").astype(np.float32)
            short_z_id[n][sp] = np.load(id_dir / f"{sp}_vecs.npy").astype(np.float32)

    if args.code_variant == "permuted_uidstable":
        permute_seed = args.permute_seed if args.permute_seed is not None else args.seed
        n_ref = args.n_list[0]
        donor_map = _build_uid_stable_permutation(
            {
                "train": train_uids_sorted,
                "val": raw_short_uids_per_n[n_ref]["val"],
                "test": raw_short_uids_per_n[n_ref]["test"],
            },
            seed=permute_seed,
        )
        train_code_by_uid = {int(uid): raw_train_codes[i] for i, uid in enumerate(train_uids_sorted)}
        train_codes = np.stack(
            [train_code_by_uid[donor_map[int(uid)]] for uid in train_uids_sorted], axis=0
        )
        for n in args.n_list:
            for sp in ("val", "test"):
                uids_sp = raw_short_uids_per_n[n][sp]
                code_by_uid = {
                    int(uid): raw_short_codes_per_n[n][sp][i] for i, uid in enumerate(uids_sp)
                }
                raw_short_codes_per_n[n][sp] = np.stack(
                    [code_by_uid[donor_map[int(uid)]] for uid in uids_sp], axis=0
                )
        logger.info(f"applied permuted_uidstable, permute_seed={permute_seed}")

    prefix_groups = build_prefix_groups(train_codes, train_uids_sorted)
    train_uid_to_idx = {int(uid): i for i, uid in enumerate(train_uids_sorted)}
    for d in (1, 2, 3):
        sizes = np.asarray([g.size for g in prefix_groups[d].values()])
        logger.info(f"prefix-{d}: {len(prefix_groups[d])} групп; mean size={sizes.mean():.1f}")

    sasrec_id_run = f"sasrec_id_seed{args.seed}"
    sasrec_content_run = f"sasrec_content_seed{args.content_seed}_mean"
    item_matrix_id = np.load(USER_VECTORS_DIR / sasrec_id_run / "item_matrix.npy").astype(np.float32)
    item_matrix_content = np.load(USER_VECTORS_DIR / sasrec_content_run / "item_matrix.npy").astype(np.float32)
    logger.info(
        f"item_matrix_id: {item_matrix_id.shape}, "
        f"item_matrix_content: {item_matrix_content.shape}"
    )

    eval_uids: dict[str, np.ndarray] = {}
    targets_per_split: dict[str, object] = {}
    for sp in ("val", "test"):
        eval_uids[sp] = load_user_ids(args.split_set, sp).cpu().numpy().astype(np.int64)
        targets_per_split[sp] = build_targets(args.split_set, sp, item_map, device="cpu")

    suffix = "" if args.code_variant == "real" else f"_{args.code_variant}"
    out_dir = OUT_ROOT / f"seed{args.seed}{suffix}"
    out_dir.mkdir(parents=True, exist_ok=True)

    summary_rows: list[dict[str, object]] = []
    per_user_rows: list[dict[str, object]] = []

    methods_real = [
        "mostpop_distinct",
        "content_knn_distinct",
        "sasrec_id_short",
        "sasrec_content_short",
        "hsk_prefix1_distinct",
        "hsk_prefix2_distinct",
        "hsk_prefix3_distinct",
    ]
    methods_permuted = [
        "hsk_prefix1_distinct",
        "hsk_prefix2_distinct",
        "hsk_prefix3_distinct",
    ]
    methods = methods_real if args.code_variant == "real" else methods_permuted

    for n in args.n_list:
        logger.info(f"=== n={n} ===")
        for sp in ("val", "test"):
            uids = eval_uids[sp]
            targets = targets_per_split[sp]
            assert np.array_equal(uids, raw_short_uids_per_n[n][sp])
            z_c = short_z_content[n][sp]
            z_i = short_z_id[n][sp]
            codes = raw_short_codes_per_n[n][sp]

            for method in methods:
                if method == "mostpop_distinct":
                    n_q = uids.shape[0]
                    items = np.tile(fallback[0], (n_q, 1))
                    scores = np.tile(fallback[1], (n_q, 1))
                    extra = {"mean_group_size": float(train_uids_sorted.shape[0])}
                elif method == "content_knn_distinct":
                    items, scores = _rank_knn(
                        z_c, z_content_train, train_uids_sorted, uids,
                        n_neighbors=args.knn_neighbors,
                        M_distinct=M_distinct, k=args.top_k, fallback=fallback,
                    )
                    extra = {"mean_group_size": float(args.knn_neighbors)}
                elif method == "sasrec_id_short":
                    items, scores = _rank_dot_full_catalog(
                        z_i, item_matrix_id, k=args.top_k,
                    )
                    extra = {"mean_group_size": float("nan")}
                elif method == "sasrec_content_short":
                    items, scores = _rank_dot_full_catalog(
                        z_c, item_matrix_content, k=args.top_k,
                    )
                    extra = {"mean_group_size": float("nan")}
                elif method.startswith("hsk_prefix"):
                    depth = int(method[len("hsk_prefix")])
                    items, scores, sizes = _rank_prefix(
                        uids, codes, prefix_groups, M_distinct,
                        depth=depth, k=args.top_k, fallback=fallback,
                        train_uid_to_idx=train_uid_to_idx,
                    )
                    extra = {
                        "mean_group_size": float(sizes[sizes > 0].mean()) if (sizes > 0).any() else 0.0,
                        "empty_group_fraction": float((sizes == 0).mean()),
                    }
                else:
                    raise ValueError(method)

                ranked = _ranked_from(uids, items, scores, n_items)
                metrics = calc_metrics(ranked, targets, METRIC_NAMES, show_progress=False)
                pu = per_user_primary(ranked, targets, k=args.top_k, show_progress=False)
                row = {
                    "seed": int(args.seed),
                    "code_variant": args.code_variant,
                    "n": int(n),
                    "method": method,
                    "split": sp,
                    "recall@10": float(metrics["recall"][10]),
                    "ndcg@10": float(metrics["ndcg"][10]),
                    "hitrate@10": float(metrics["hitrate"][10]),
                    "coverage@10": float(metrics["coverage"][10]),
                    **extra,
                }
                summary_rows.append(row)
                logger.info(
                    f"  {sp:<4s} {method:<26s} ndcg@10={row['ndcg@10']:.4f} "
                    f"recall@10={row['recall@10']:.4f} hitrate@10={row['hitrate@10']:.4f}"
                )

                u_pu = pu["user_ids"].cpu().numpy()
                r_pu = pu["recall"].cpu().numpy()
                n_pu = pu["ndcg"].cpu().numpy()
                for u, r, nd in zip(u_pu.tolist(), r_pu.tolist(), n_pu.tolist(), strict=True):
                    per_user_rows.append({
                        "seed": int(args.seed),
                        "code_variant": args.code_variant,
                        "n": int(n),
                        "method": method,
                        "split": sp,
                        "uid": int(u),
                        "recall@10": float(r),
                        "ndcg@10": float(nd),
                    })

    pl.DataFrame(summary_rows).write_csv(out_dir / "summary.csv")
    pl.DataFrame(per_user_rows).write_parquet(out_dir / "per_user.parquet")
    cfg = vars(args).copy()
    cfg["sasrec_id_run"] = sasrec_id_run
    cfg["sasrec_content_run"] = sasrec_content_run
    cfg["hsk_run"] = hsk_run
    with open(out_dir / "config.json", "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)
    logger.info(f"DONE. outputs → {out_dir}")


if __name__ == "__main__":
    main()
