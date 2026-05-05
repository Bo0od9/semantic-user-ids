"""P1 — candidate generation + SASRec-ID reranking."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import polars as pl
import torch
from scipy.sparse import csr_matrix

from src.data import (
    ITEM_EMBEDDINGS_PARQUET,
    SAVED_DIR,
    USER_VECTORS_DIR,
    build_targets,
    load_item_id_map,
    load_popularity,
    load_user_ids,
    resolve_split_parquet,
)
from src.metrics import Ranked, calc_metrics, per_user_primary
from src.retrieval import (
    binarize_csr,
    build_prefix_groups,
    build_uid_stable_permutation,
    build_user_item_matrix,
    group_count_vector,
    group_items_sorted,
    is_self_in_group,
    items_sorted_from_counts,
    knn_neighbors,
    loo_count_vector,
    pad_to_M,
    score_candidates,
    topM_global,
    top_k_with_tiebreak,
    union_with_priority,
)
from src.sasrec.dataset import load_user_sequences

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

HSKMEANS_CODES_DIR = REPO_ROOT / "research" / "hskmeans" / "artifacts" / "user_codes"
OUT_ROOT = SAVED_DIR / "candidate_generation"

DEFAULT_M_LIST = [50, 100, 200, 500, 1000, 2000, 5000]
DEFAULT_KNN_NEIGHBORS = 50




def _top_M_by_group(
    group_train_indices: np.ndarray,
    M_distinct: csr_matrix,
    M: int,
    fallback_top: np.ndarray,
) -> np.ndarray:
    primary = group_items_sorted(group_train_indices, M_distinct)
    return pad_to_M(primary, fallback_top, M, n_items=M_distinct.shape[1])




def gen_global_pop(
    n_q: int,
    M: int,
    fallback_top: np.ndarray,
) -> np.ndarray:
    """``(n_q, M)``: the same top-M for every user."""
    row = topM_global(fallback_top, M)
    return np.tile(row, (n_q, 1))


def gen_prefix(
    split_codes: np.ndarray,
    prefix_groups: list[dict[tuple[int, ...], np.ndarray]],
    M_distinct: csr_matrix,
    depth: int,
    M: int,
    fallback_top: np.ndarray,
    query_uids: np.ndarray,
    train_uid_to_idx: dict[int, int],
) -> tuple[np.ndarray, list[np.ndarray]]:
    """Returns ``(candidates (n_q, M), per_user_group_items_sorted)`` with"""
    n_q = split_codes.shape[0]
    out = np.zeros((n_q, M), dtype=np.int64)
    raw_per_user: list[np.ndarray] = []
    n_items = M_distinct.shape[1]
    non_member_sorted: dict[tuple[int, ...], np.ndarray] = {}
    group_data: dict[tuple[int, ...], tuple[np.ndarray, np.ndarray]] = {}

    for i in range(n_q):
        key = tuple(int(x) for x in split_codes[i, :depth])
        gd = group_data.get(key)
        if gd is None:
            g = prefix_groups[depth].get(key, np.empty(0, dtype=np.int64))
            sorted_g = np.sort(g) if g.size > 0 else g
            counts = group_count_vector(g, M_distinct)
            gd = (sorted_g, counts)
            group_data[key] = gd
        sorted_g, counts = gd
        self_idx = train_uid_to_idx.get(int(query_uids[i]))
        in_group = is_self_in_group(self_idx, sorted_g)
        if not in_group:
            cached_sorted = non_member_sorted.get(key)
            if cached_sorted is None:
                cached_sorted = items_sorted_from_counts(counts)
                non_member_sorted[key] = cached_sorted
            raw = cached_sorted
        else:
            loo_counts = loo_count_vector(counts, sorted_g, self_idx, M_distinct)
            raw = items_sorted_from_counts(loo_counts)
        raw_per_user.append(raw)
        out[i] = pad_to_M(raw, fallback_top, M, n_items=n_items)
    return out, raw_per_user


def gen_continuous_knn(
    z_query: np.ndarray,
    z_train: np.ndarray,
    train_uids_sorted: np.ndarray,
    query_uids: np.ndarray,
    n_neighbors: int,
    M_distinct: csr_matrix,
    M: int,
    fallback_top: np.ndarray,
) -> np.ndarray:
    neigh = knn_neighbors(
        query_vecs=z_query,
        train_vecs=z_train,
        k=n_neighbors,
        query_user_ids=query_uids,
        train_user_ids=train_uids_sorted,
        exclude_self=True,
    )
    n_q = query_uids.shape[0]
    out = np.zeros((n_q, M), dtype=np.int64)
    for i in range(n_q):
        out[i] = _top_M_by_group(neigh[i], M_distinct, M, fallback_top)
    return out


def gen_union_semantic(
    raw_prefix3: list[np.ndarray],
    raw_prefix2: list[np.ndarray],
    fallback_top: np.ndarray,
    M: int,
    n_items: int,
) -> np.ndarray:
    """Union of raw prefix3 and raw prefix2 group items plus global pop, up to M."""
    n_q = len(raw_prefix3)
    out = np.zeros((n_q, M), dtype=np.int64)
    fb_list = fallback_top.tolist()
    for i in range(n_q):
        seen: set[int] = set()
        merged: list[int] = []
        for arr in (raw_prefix3[i].tolist(), raw_prefix2[i].tolist(), fb_list):
            for it in arr:
                it_i = int(it)
                if it_i in seen:
                    continue
                seen.add(it_i)
                merged.append(it_i)
                if len(merged) >= M:
                    break
            if len(merged) >= M:
                break
        if len(merged) < M:
            for j in range(n_items):
                if j in seen:
                    continue
                merged.append(int(j))
                if len(merged) >= M:
                    break
        out[i] = np.asarray(merged[:M], dtype=np.int64)
    return out




def candidate_metrics(
    candidates: np.ndarray,
    targets_by_uid: dict[int, set[int]],
    uids: np.ndarray,
    n_items: int,
) -> dict[str, np.ndarray | float]:
    """Per-user ``candidate_recall@M`` and ``candidate_hitrate@M`` plus aggregates."""
    n_q, M = candidates.shape
    rec = np.zeros(n_q, dtype=np.float64)
    hit = np.zeros(n_q, dtype=np.float64)
    target_lens = np.zeros(n_q, dtype=np.int64)
    unique_items: set[int] = set()
    for i in range(n_q):
        tgt = targets_by_uid.get(int(uids[i]), set())
        target_lens[i] = len(tgt)
        if len(tgt) == 0:
            continue
        cands = candidates[i]
        cand_set = set(int(x) for x in cands.tolist())
        hits = sum(1 for t in tgt if t in cand_set)
        rec[i] = hits / len(tgt)
        hit[i] = 1.0 if hits > 0 else 0.0
        unique_items.update(cand_set)
    coverage = float(len(unique_items)) / float(n_items)
    return {
        "candidate_recall_per_user": rec.astype(np.float32),
        "candidate_hitrate_per_user": hit.astype(np.float32),
        "candidate_recall_mean": float(rec[target_lens > 0].mean()) if (target_lens > 0).any() else 0.0,
        "candidate_hitrate_mean": float(hit[target_lens > 0].mean()) if (target_lens > 0).any() else 0.0,
        "candidate_coverage": coverage,
    }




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




def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--branching-tag", default="16-8-8")
    parser.add_argument("--min-cluster-size", type=int, default=5)
    parser.add_argument("--source-run", default="sasrec_content_seed42_mean",
                        help="run_name SASRec-Content для z_u^content (kNN-генератор)")
    parser.add_argument("--sasrec-id-run", default=None,
                        help="run_name SASRec-ID для reranker; default = sasrec_id_seed{seed}")
    parser.add_argument("--split-set", default="full")
    parser.add_argument("--M-list", type=int, nargs="+", default=DEFAULT_M_LIST)
    parser.add_argument("--knn-neighbors", type=int, default=DEFAULT_KNN_NEIGHBORS)
    parser.add_argument(
        "--code-variant",
        choices=["real", "permuted_uidstable"],
        default="real",
    )
    parser.add_argument(
        "--permute-seed",
        type=int,
        default=None,
        help="Seed для permutation map (default = --seed).",
    )
    parser.add_argument("--top-k", type=int, default=10, help="rerank topK для финальных метрик")
    parser.add_argument("--hsk-run-name", default=None,
                        help="Override HSK run name (e.g. hskmeans_id_B16-8-8_m5_seed42)")
    parser.add_argument("--out-tag", default=None,
                        help="Output dir tag (e.g. 'id' → seed{seed}_id).")
    args = parser.parse_args()

    sasrec_run = args.sasrec_id_run or f"sasrec_id_seed{args.seed}"
    sasrec_dir = REPO_ROOT / "artifacts" / "user_vectors" / sasrec_run
    assert sasrec_dir.exists(), f"missing SASRec-ID artifacts: {sasrec_dir}"
    logger.info(f"sasrec-id run: {sasrec_run}")

    if args.hsk_run_name is not None:
        hsk_run = args.hsk_run_name
    else:
        hsk_run = f"hskmeans_B{args.branching_tag}_m{args.min_cluster_size}_seed{args.seed}"
    hsk_dir = HSKMEANS_CODES_DIR / hsk_run
    assert hsk_dir.exists(), f"missing hsk codes: {hsk_dir}"

    item_map = load_item_id_map()
    n_items = item_map.n_items
    logger.info(f"catalog: n_items={n_items}")

    train_seqs = load_user_sequences(
        [resolve_split_parquet(args.split_set, "train")], item_map
    )
    train_uids_sorted = np.asarray(sorted(train_seqs.keys()), dtype=np.int64)
    M_listens = build_user_item_matrix(train_seqs, train_uids_sorted, n_items)
    M_distinct = binarize_csr(M_listens)

    distinct_pop = np.asarray(M_distinct.sum(axis=0)).flatten().astype(np.int64)
    fb_distinct_top, _ = top_k_with_tiebreak(distinct_pop, k=max(args.M_list))
    fb_distinct_top = fb_distinct_top.astype(np.int64)
    logger.info(f"global distinct top: top-1 count = {distinct_pop.max()}")

    train_codes = np.load(hsk_dir / "train_codes.npy").astype(np.int64)
    train_codes_uids = np.load(hsk_dir / "train_user_ids.npy").astype(np.int64)
    assert np.array_equal(train_codes_uids, train_uids_sorted)

    raw_split_codes: dict[str, np.ndarray] = {}
    raw_split_uids: dict[str, np.ndarray] = {}
    for sp in ("val", "test"):
        raw_split_codes[sp] = np.load(hsk_dir / f"{sp}_codes.npy").astype(np.int64)
        raw_split_uids[sp] = np.load(hsk_dir / f"{sp}_user_ids.npy").astype(np.int64)

    if args.code_variant == "permuted_uidstable":
        permute_seed = args.permute_seed if args.permute_seed is not None else args.seed
        donor_map = build_uid_stable_permutation(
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
        logger.info(f"applied permuted_uidstable, permute_seed={permute_seed}")

    prefix_groups = build_prefix_groups(train_codes, train_uids_sorted)
    train_uid_to_idx = {int(uid): i for i, uid in enumerate(train_uids_sorted)}
    for d in (1, 2, 3):
        sizes = np.asarray([g.size for g in prefix_groups[d].values()])
        logger.info(f"prefix-{d}: {len(prefix_groups[d])} групп, mean size={sizes.mean():.1f}")

    src_dir = USER_VECTORS_DIR / args.source_run
    z_content_train = np.load(src_dir / "train_vecs.npy").astype(np.float32)
    src_train_uids = np.load(src_dir / "train_user_ids.npy").astype(np.int64)
    assert np.array_equal(src_train_uids, train_uids_sorted), (
        "source-run train uids must match cohort"
    )

    z_id_train = np.load(sasrec_dir / "train_vecs.npy").astype(np.float32)
    item_matrix = np.load(sasrec_dir / "item_matrix.npy").astype(np.float32)
    sas_train_uids = np.load(sasrec_dir / "train_user_ids.npy").astype(np.int64)
    del z_id_train, sas_train_uids

    eval_data: dict[str, dict[str, object]] = {}
    for sp in ("val", "test"):
        sp_uids = load_user_ids(args.split_set, sp).cpu().numpy().astype(np.int64)
        targets = build_targets(args.split_set, sp, item_map, device="cpu")
        targets_by_uid: dict[int, set[int]] = {}
        for u, items in zip(targets.user_ids.cpu().numpy().tolist(), targets.item_ids):
            targets_by_uid[int(u)] = set(int(x) for x in items.cpu().numpy().tolist())

        sp_codes = raw_split_codes[sp]
        sp_code_uids = raw_split_uids[sp]
        assert np.array_equal(sp_code_uids, sp_uids), f"{sp}: code uid mismatch"

        z_q_content = np.load(src_dir / f"{sp}_vecs.npy").astype(np.float32)

        z_q_id = np.load(sasrec_dir / f"{sp}_vecs.npy").astype(np.float32)
        sas_uids = np.load(sasrec_dir / f"{sp}_user_ids.npy").astype(np.int64)
        assert np.array_equal(sas_uids, sp_uids), f"{sp}: SASRec-ID uid mismatch"

        eval_data[sp] = {
            "uids": sp_uids,
            "targets": targets,
            "targets_by_uid": targets_by_uid,
            "codes": sp_codes,
            "z_content": z_q_content,
            "z_id": z_q_id,
        }
        logger.info(f"{sp}: n_query={sp_uids.shape[0]}")

    suffix = "" if args.code_variant == "real" else f"_{args.code_variant}"
    tag = f"_{args.out_tag}" if args.out_tag else ""
    out_dir = OUT_ROOT / f"seed{args.seed}{tag}{suffix}"
    out_dir.mkdir(parents=True, exist_ok=True)

    full_metrics: dict[str, dict[str, float]] = {}
    sas_metrics_path = REPO_ROOT / "saved" / sasrec_run / "metrics.json"
    if sas_metrics_path.exists():
        with open(sas_metrics_path) as f:
            sas_full = json.load(f)
        for sp in ("val", "test"):
            full_metrics[sp] = {
                "ndcg@10": float(sas_full[sp]["ndcg"]["10"]),
                "recall@10": float(sas_full[sp]["recall"]["10"]),
                "hitrate@10": float(sas_full[sp]["hitrate"]["10"]),
            }
        logger.info(f"loaded full-catalog SASRec-ID metrics: {full_metrics}")

    summary_rows: list[dict[str, object]] = []
    cand_per_user_rows: list[dict[str, object]] = []
    rerank_per_user_rows: list[dict[str, object]] = []

    metric_names = [f"{m}@{k}" for m in ("recall", "ndcg", "hitrate", "coverage") for k in (10,)]

    for sp in ("val", "test"):
        uids = eval_data[sp]["uids"]                  # type: ignore[index]
        targets = eval_data[sp]["targets"]            # type: ignore[index]
        targets_by_uid = eval_data[sp]["targets_by_uid"]  # type: ignore[index]
        codes = eval_data[sp]["codes"]                # type: ignore[index]
        z_content = eval_data[sp]["z_content"]        # type: ignore[index]
        z_id = eval_data[sp]["z_id"]                  # type: ignore[index]

        for M in args.M_list:
            generators: dict[str, np.ndarray] = {}
            generators["global_pop"] = gen_global_pop(uids.shape[0], M, fb_distinct_top)
            cands_p2, raw_p2 = gen_prefix(
                codes, prefix_groups, M_distinct, depth=2, M=M, fallback_top=fb_distinct_top,
                query_uids=uids, train_uid_to_idx=train_uid_to_idx,
            )
            cands_p3, raw_p3 = gen_prefix(
                codes, prefix_groups, M_distinct, depth=3, M=M, fallback_top=fb_distinct_top,
                query_uids=uids, train_uid_to_idx=train_uid_to_idx,
            )
            generators["hsk_prefix2_distinct"] = cands_p2
            generators["hsk_prefix3_distinct"] = cands_p3
            generators["continuous_knn"] = gen_continuous_knn(
                z_content, z_content_train, train_uids_sorted, uids,
                n_neighbors=args.knn_neighbors, M_distinct=M_distinct,
                M=M, fallback_top=fb_distinct_top,
            )
            generators["union_semantic"] = gen_union_semantic(
                raw_p3, raw_p2, fb_distinct_top, M=M, n_items=n_items,
            )

            for gname, cands in generators.items():
                cm = candidate_metrics(cands, targets_by_uid, uids, n_items=n_items)
                items, scores = score_candidates(cands, z_id, item_matrix, top_k=args.top_k)
                ranked = _ranked_from(uids, items, scores, n_items)
                rmetrics = calc_metrics(ranked, targets, metric_names, show_progress=False)
                pu = per_user_primary(ranked, targets, k=args.top_k, show_progress=False)

                for u, r, h in zip(
                    uids.tolist(),
                    cm["candidate_recall_per_user"].tolist(),
                    cm["candidate_hitrate_per_user"].tolist(),
                    strict=True,
                ):
                    cand_per_user_rows.append({
                        "split": sp, "generator": gname, "M": M,
                        "uid": int(u),
                        "candidate_recall": float(r),
                        "candidate_hitrate": float(h),
                    })

                ru = pu["user_ids"].cpu().numpy()
                rr = pu["recall"].cpu().numpy()
                rn = pu["ndcg"].cpu().numpy()
                for u, r, n in zip(ru.tolist(), rr.tolist(), rn.tolist(), strict=True):
                    rerank_per_user_rows.append({
                        "split": sp, "generator": gname, "M": M,
                        "uid": int(u),
                        "recall@10": float(r), "ndcg@10": float(n),
                    })

                row = {
                    "seed": args.seed,
                    "code_variant": args.code_variant,
                    "split": sp,
                    "generator": gname,
                    "M": int(M),
                    "candidate_recall@M": float(cm["candidate_recall_mean"]),
                    "candidate_hitrate@M": float(cm["candidate_hitrate_mean"]),
                    "candidate_coverage": float(cm["candidate_coverage"]),
                    "rerank_recall@10": float(rmetrics["recall"][10]),
                    "rerank_ndcg@10": float(rmetrics["ndcg"][10]),
                    "rerank_hitrate@10": float(rmetrics["hitrate"][10]),
                    "rerank_coverage@10": float(rmetrics["coverage"][10]),
                }
                if sp in full_metrics:
                    row["ratio_ndcg10_to_full"] = (
                        row["rerank_ndcg@10"] / full_metrics[sp]["ndcg@10"]
                    )
                summary_rows.append(row)
                logger.info(
                    f"  {sp} {gname:<22s} M={M:<5d} "
                    f"cand_recall@M={row['candidate_recall@M']:.4f} "
                    f"rerank_ndcg@10={row['rerank_ndcg@10']:.4f} "
                    f"rerank_recall@10={row['rerank_recall@10']:.4f}"
                )

    pl.DataFrame(summary_rows).write_csv(out_dir / "summary.csv")
    pl.DataFrame(rerank_per_user_rows).write_parquet(out_dir / "per_user.parquet")
    pl.DataFrame(cand_per_user_rows).write_parquet(out_dir / "candidate_per_user.parquet")
    cfg_dump = vars(args).copy()
    cfg_dump["sasrec_id_run"] = sasrec_run
    cfg_dump["full_metrics"] = full_metrics
    with open(out_dir / "config.json", "w", encoding="utf-8") as f:
        json.dump(cfg_dump, f, indent=2)
    logger.info(f"DONE. outputs → {out_dir}")


if __name__ == "__main__":
    main()
