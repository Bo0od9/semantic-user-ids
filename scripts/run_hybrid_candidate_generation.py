"""Hybrid candidate-generation runner."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import numpy as np
import polars as pl

import run_efficiency_frontier as ef

from src.data import (
    SAVED_DIR,
    USER_VECTORS_DIR,
    build_targets,
    load_item_id_map,
    load_user_ids,
    resolve_split_parquet,
)
from src.metrics import (
    calc_metrics,
    per_user_primary,
    popularity_quantile_mask,
)
from src.retrieval import (
    binarize_csr,
    build_prefix_groups,
    build_user_item_matrix,
    score_candidates,
    top_k_with_tiebreak,
)
from src.retrieval.compat_candidates import (
    _build_group_pop_index,
    gen_compat_prefix_pop,
    load_compat_pack,
)
from src.retrieval.hybrid_candidates import gen_hybrid_allocation_pad
from src.sasrec.dataset import load_user_sequences

logger = logging.getLogger("run_hybrid_candidate_generation")

SOURCE_PAIRS = {
    "global_pop+compat":     ("global_pop", "compat_prefix_pop_real"),
    "hsk_prefix3+compat":    ("hsk_prefix3_distinct_real", "compat_prefix_pop_real"),
    "continuous_knn+compat": ("continuous_knn", "compat_prefix_pop_real"),
}

DEFAULT_ALLOCATION_GRID = {
    1000: [(900, 100), (800, 200), (700, 300)],
    100:  [(90, 10), (80, 20), (70, 30)],
}


def _parse_allocation_grid(spec: str | None, M: int) -> list[tuple[int, int]]:
    """Parse a CLI grid string like '900:100,800:200,700:300' or fall back to defaults."""
    if not spec:
        return DEFAULT_ALLOCATION_GRID[M]
    out: list[tuple[int, int]] = []
    for tok in spec.split(","):
        a, b = tok.strip().split(":")
        out.append((int(a), int(b)))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--seen-policy", choices=["keep_seen", "exclude_seen"], default="keep_seen")
    parser.add_argument(
        "--source-pair",
        action="append",
        choices=list(SOURCE_PAIRS.keys()),
        help="Repeatable; default = all 3 pairs.",
    )
    parser.add_argument("--M-list", type=int, nargs="+", default=[100, 1000])
    parser.add_argument("--allocation-grid-1000", default=None,
                        help="Custom grid for M=1000, format 'K1:K2,K1:K2,...'")
    parser.add_argument("--allocation-grid-100", default=None,
                        help="Custom grid for M=100, format 'K1:K2,K1:K2,...'")
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--branching-tag", default="16-8-8")
    parser.add_argument("--min-cluster-size", type=int, default=5)
    parser.add_argument("--du", type=int, default=3)
    parser.add_argument("--di", type=int, default=3)
    parser.add_argument("--source-run", default=None,
                        help="SASRec-Content run; default = sasrec_content_seed{seed}_mean")
    parser.add_argument("--sasrec-id-run", default=None,
                        help="SASRec-ID run; default = sasrec_id_seed{seed}")
    parser.add_argument("--split-set", default="full")
    parser.add_argument("--knn-neighbors", type=int, default=50)
    parser.add_argument("--out-subdir", default=None,
                        help="Default = hybrid_candidate_generation_{seen_policy}.")
    parser.add_argument("--user-codes-run", default=None)
    parser.add_argument("--item-codes-run", default=None)
    parser.add_argument("--compat-run", default=None)
    args = parser.parse_args()

    exclude_seen = args.seen_policy == "exclude_seen"
    pairs = list(args.source_pair) if args.source_pair else list(SOURCE_PAIRS.keys())
    out_subdir = args.out_subdir or f"hybrid_candidate_generation_{args.seen_policy}"

    grids: dict[int, list[tuple[int, int]]] = {}
    for M in args.M_list:
        if M == 1000:
            grids[M] = _parse_allocation_grid(args.allocation_grid_1000, 1000)
        elif M == 100:
            grids[M] = _parse_allocation_grid(args.allocation_grid_100, 100)
        else:
            raise ValueError(f"No default allocation grid for M={M}; pass --allocation-grid-*")

    sasrec_run = args.sasrec_id_run or f"sasrec_id_seed{args.seed}"
    sasrec_dir = REPO_ROOT / "artifacts" / "user_vectors" / sasrec_run
    assert sasrec_dir.exists(), f"missing SASRec-ID artifacts: {sasrec_dir}"
    logger.info("sasrec-id run: %s", sasrec_run)

    hsk_run = args.user_codes_run or (
        f"hskmeans_B{args.branching_tag}_m{args.min_cluster_size}_seed{args.seed}"
    )
    hsk_dir = ef.HSKMEANS_CODES_DIR / hsk_run
    assert hsk_dir.exists(), f"missing hsk user codes: {hsk_dir}"
    item_run = args.item_codes_run or (
        f"hsk_content_B{args.branching_tag}_m{args.min_cluster_size}_seed{args.seed}"
    )
    item_codes_dir = ef.ITEM_CODES_DIR / item_run
    assert item_codes_dir.exists(), f"missing hsk item codes: {item_codes_dir}"
    compat_run = args.compat_run or f"hsk_user_x_hsk_item_seed{args.seed}"
    compat_dir = ef.COMPAT_DIR / compat_run
    assert compat_dir.exists(), f"missing compat tables: {compat_dir}"
    source_run = args.source_run or f"sasrec_content_seed{args.seed}_mean"

    logger.info(
        "config: seed=%d policy=%s pairs=%s grids=%s",
        args.seed, args.seen_policy, pairs, grids,
    )

    item_id_map = load_item_id_map()
    n_items = item_id_map.n_items

    train_seqs = load_user_sequences(
        [resolve_split_parquet(args.split_set, "train")], item_id_map
    )
    train_uids_sorted = np.asarray(sorted(train_seqs.keys()), dtype=np.int64)
    M_listens = build_user_item_matrix(train_seqs, train_uids_sorted, n_items)
    M_distinct = binarize_csr(M_listens)
    distinct_pop = np.asarray(M_distinct.sum(axis=0)).flatten().astype(np.int64)
    fb_distinct_top, _ = top_k_with_tiebreak(distinct_pop, k=max(args.M_list))
    fb_distinct_top = fb_distinct_top.astype(np.int64)
    logger.info("catalog: n_items=%d, train cohort=%d", n_items, train_uids_sorted.shape[0])

    is_tail_item = popularity_quantile_mask(distinct_pop, q_low=0.0, q_high=0.25)

    train_codes = np.load(hsk_dir / "train_codes.npy").astype(np.int64)
    train_codes_uids = np.load(hsk_dir / "train_user_ids.npy").astype(np.int64)
    assert np.array_equal(train_codes_uids, train_uids_sorted)
    raw_split_codes: dict[str, np.ndarray] = {}
    raw_split_uids: dict[str, np.ndarray] = {}
    for sp in ("val", "test"):
        raw_split_codes[sp] = np.load(hsk_dir / f"{sp}_codes.npy").astype(np.int64)
        raw_split_uids[sp] = np.load(hsk_dir / f"{sp}_user_ids.npy").astype(np.int64)

    prefix_groups_real = build_prefix_groups(train_codes, train_uids_sorted)
    train_uid_to_idx = {int(uid): i for i, uid in enumerate(train_uids_sorted)}

    all_uids, uid_to_row = ef._build_cohort(args.split_set)
    user_codes_hsk_cohort = ef._hsk_codes_for_cohort(hsk_dir, all_uids, uid_to_row)
    cohort_listens = ef._build_cohort_listens(
        train_seqs, train_uids_sorted, all_uids, uid_to_row, n_items
    )

    compat_pack_real = load_compat_pack(
        compat_dir=compat_dir,
        du=args.du,
        di=args.di,
        user_codes_hsk=user_codes_hsk_cohort,
        user_listens_csr=cohort_listens,
        n_items=n_items,
    )
    group_pop_index_real = _build_group_pop_index(compat_pack_real, distinct_pop)

    item_matrix = np.load(sasrec_dir / "item_matrix.npy").astype(np.float32)
    item_emb_norm = item_matrix / (np.linalg.norm(item_matrix, axis=1, keepdims=True) + 1e-8)

    src_dir = USER_VECTORS_DIR / source_run
    z_content_train = np.load(src_dir / "train_vecs.npy").astype(np.float32)
    src_train_uids = np.load(src_dir / "train_user_ids.npy").astype(np.int64)
    assert np.array_equal(src_train_uids, train_uids_sorted)

    eval_data: dict[str, dict[str, object]] = {}
    for sp in ("val", "test"):
        sp_uids = load_user_ids(args.split_set, sp).cpu().numpy().astype(np.int64)
        targets = build_targets(args.split_set, sp, item_id_map, device="cpu")
        targets_by_uid: dict[int, set[int]] = {}
        for u, items in zip(targets.user_ids.cpu().numpy().tolist(), targets.item_ids):
            targets_by_uid[int(u)] = set(int(x) for x in items.cpu().numpy().tolist())

        sp_codes = raw_split_codes[sp]
        sp_code_uids = raw_split_uids[sp]
        assert np.array_equal(sp_code_uids, sp_uids)

        z_q_content = np.load(src_dir / f"{sp}_vecs.npy").astype(np.float32)
        z_q_id = np.load(sasrec_dir / f"{sp}_vecs.npy").astype(np.float32)
        sas_uids = np.load(sasrec_dir / f"{sp}_user_ids.npy").astype(np.int64)
        assert np.array_equal(sas_uids, sp_uids)

        cohort_rows = np.array(
            [uid_to_row[int(u)] for u in sp_uids.tolist()], dtype=np.int64
        )
        sp_user_seen_csr = cohort_listens[cohort_rows]

        eval_data[sp] = {
            "uids": sp_uids,
            "targets": targets,
            "targets_by_uid": targets_by_uid,
            "codes_real": sp_codes,
            "z_content": z_q_content,
            "z_id": z_q_id,
            "cohort_rows": cohort_rows,
            "user_seen_csr": sp_user_seen_csr,
        }
        logger.info("%s: n_query=%d", sp, sp_uids.shape[0])

    out_root = SAVED_DIR / out_subdir
    out_dir = out_root / f"seed{args.seed}"
    out_dir.mkdir(parents=True, exist_ok=True)
    logger.info("out_dir: %s", out_dir)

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
        logger.info("loaded full-catalog SASRec-ID metrics")

    summary_rows: list[dict[str, object]] = []
    cand_per_user_rows: list[dict[str, object]] = []
    rerank_per_user_rows: list[dict[str, object]] = []
    metric_names = [f"{m}@{k}" for m in ("recall", "ndcg", "hitrate", "coverage") for k in (args.top_k,)]

    pure_names_needed: set[str] = {"global_pop", "compat_prefix_pop_real"}
    for p in pairs:
        a_name, _ = SOURCE_PAIRS[p]
        pure_names_needed.add(a_name)

    for sp in ("val", "test"):
        uids = eval_data[sp]["uids"]                       # type: ignore[index]
        targets = eval_data[sp]["targets"]                 # type: ignore[index]
        targets_by_uid = eval_data[sp]["targets_by_uid"]   # type: ignore[index]
        codes_real = eval_data[sp]["codes_real"]           # type: ignore[index]
        z_content = eval_data[sp]["z_content"]             # type: ignore[index]
        z_id = eval_data[sp]["z_id"]                       # type: ignore[index]
        cohort_rows = eval_data[sp]["cohort_rows"]         # type: ignore[index]
        sp_user_seen_csr = eval_data[sp]["user_seen_csr"]  # type: ignore[index]

        for M in args.M_list:
            grid = grids[M]
            logger.info("=== split=%s M=%d grid=%s ===", sp, M, grid)

            pure_cands: dict[str, np.ndarray] = {}
            if "global_pop" in pure_names_needed:
                pure_cands["global_pop"] = ef.gen_global_pop(
                    uids.shape[0], M, fb_distinct_top,
                    exclude_seen=exclude_seen,
                    user_seen_csr=sp_user_seen_csr if exclude_seen else None,
                    n_items=n_items,
                )
            if "hsk_prefix3_distinct_real" in pure_names_needed:
                pure_cands["hsk_prefix3_distinct_real"] = ef.gen_prefix(
                    codes_real, prefix_groups_real, M_distinct,
                    depth=3, M=M, fallback_top=fb_distinct_top,
                    query_uids=uids, train_uid_to_idx=train_uid_to_idx,
                    exclude_seen=exclude_seen,
                    user_seen_csr=sp_user_seen_csr if exclude_seen else None,
                )
            if "continuous_knn" in pure_names_needed:
                pure_cands["continuous_knn"] = ef.gen_continuous_knn(
                    z_content, z_content_train, train_uids_sorted, uids,
                    n_neighbors=args.knn_neighbors, M_distinct=M_distinct,
                    M=M, fallback_top=fb_distinct_top,
                    exclude_seen=exclude_seen,
                    user_seen_csr=sp_user_seen_csr if exclude_seen else None,
                )
            if "compat_prefix_pop_real" in pure_names_needed:
                pure_cands["compat_prefix_pop_real"] = gen_compat_prefix_pop(
                    pack=compat_pack_real,
                    query_user_rows=cohort_rows,
                    distinct_pop=distinct_pop,
                    M=M,
                    fallback_top=fb_distinct_top,
                    n_items=n_items,
                    group_pop_index=group_pop_index_real,
                    use_loo=True,
                    exclude_seen=exclude_seen,
                    user_seen_csr=cohort_listens if exclude_seen else None,
                )

            for gname, cands in pure_cands.items():
                _record_run(
                    cands=cands, gname=gname, pair_name=f"pure_{gname}",
                    source_a=None, source_b=None, K1=None, K2=None,
                    split=sp, M=M, seed=args.seed, seen_policy=args.seen_policy,
                    uids=uids, targets=targets, targets_by_uid=targets_by_uid,
                    z_id=z_id, item_matrix=item_matrix, item_emb_norm=item_emb_norm,
                    distinct_pop=distinct_pop, is_tail_item=is_tail_item,
                    top_k=args.top_k, n_items=n_items,
                    metric_names=metric_names, full_metrics=full_metrics,
                    summary_rows=summary_rows, cand_per_user_rows=cand_per_user_rows,
                    rerank_per_user_rows=rerank_per_user_rows,
                )

            for pair_name in pairs:
                a_name, b_name = SOURCE_PAIRS[pair_name]
                src_a = pure_cands[a_name]
                src_b = pure_cands[b_name]
                for K1, K2 in grid:
                    if K1 + K2 > M:
                        logger.warning(
                            "skip K1+K2=%d > M=%d for pair=%s", K1 + K2, M, pair_name
                        )
                        continue
                    cands_hybrid = gen_hybrid_allocation_pad(
                        src_a, src_b, K1=K1, K2=K2, M=M,
                        global_pop_fallback=fb_distinct_top,
                        exclude_seen=exclude_seen,
                        user_seen_csr=sp_user_seen_csr if exclude_seen else None,
                        n_items=n_items,
                    )
                    gname = f"hybrid_{pair_name}_K{K1}_K{K2}"
                    _record_run(
                        cands=cands_hybrid, gname=gname, pair_name=pair_name,
                        source_a=a_name, source_b=b_name, K1=K1, K2=K2,
                        split=sp, M=M, seed=args.seed, seen_policy=args.seen_policy,
                        uids=uids, targets=targets, targets_by_uid=targets_by_uid,
                        z_id=z_id, item_matrix=item_matrix, item_emb_norm=item_emb_norm,
                        distinct_pop=distinct_pop, is_tail_item=is_tail_item,
                        top_k=args.top_k, n_items=n_items,
                        metric_names=metric_names, full_metrics=full_metrics,
                        summary_rows=summary_rows, cand_per_user_rows=cand_per_user_rows,
                        rerank_per_user_rows=rerank_per_user_rows,
                    )

    pl.DataFrame(summary_rows).write_csv(out_dir / "summary.csv")
    pl.DataFrame(rerank_per_user_rows).write_parquet(out_dir / "per_user.parquet")
    pl.DataFrame(cand_per_user_rows).write_parquet(out_dir / "candidate_per_user.parquet")
    cfg_dump = vars(args).copy()
    cfg_dump["sasrec_id_run"] = sasrec_run
    cfg_dump["source_run"] = source_run
    cfg_dump["compat_run"] = compat_run
    cfg_dump["item_codes_run"] = item_run
    cfg_dump["hsk_run"] = hsk_run
    cfg_dump["full_metrics"] = full_metrics
    cfg_dump["pairs"] = pairs
    cfg_dump["allocation_grids"] = {str(M): grid for M, grid in grids.items()}
    cfg_dump["eval_users"] = {sp: int(eval_data[sp]["uids"].shape[0]) for sp in ("val", "test")}  # type: ignore[index]
    with open(out_dir / "config.json", "w", encoding="utf-8") as f:
        json.dump(cfg_dump, f, indent=2)
    logger.info("DONE → %s", out_dir)


def _record_run(
    *,
    cands: np.ndarray,
    gname: str,
    pair_name: str,
    source_a: str | None,
    source_b: str | None,
    K1: int | None,
    K2: int | None,
    split: str,
    M: int,
    seed: int,
    seen_policy: str,
    uids: np.ndarray,
    targets,
    targets_by_uid: dict[int, set[int]],
    z_id: np.ndarray,
    item_matrix: np.ndarray,
    item_emb_norm: np.ndarray,
    distinct_pop: np.ndarray,
    is_tail_item: np.ndarray,
    top_k: int,
    n_items: int,
    metric_names: list[str],
    full_metrics: dict[str, dict[str, float]],
    summary_rows: list[dict[str, object]],
    cand_per_user_rows: list[dict[str, object]],
    rerank_per_user_rows: list[dict[str, object]],
) -> None:
    """Score candidates, compute metrics, and append rows to the three output containers."""
    cm = ef.candidate_metrics(cands, targets_by_uid, uids, n_items=n_items)
    items, scores = score_candidates(cands, z_id, item_matrix, top_k=top_k)
    ranked = ef._ranked_from(uids, items, scores, n_items)
    rmetrics = calc_metrics(ranked, targets, metric_names, show_progress=False)
    pu = per_user_primary(ranked, targets, k=top_k, show_progress=False)
    tail = ef._tail_metrics(
        ranked, targets,
        is_tail_item=is_tail_item, distinct_pop=distinct_pop,
        item_emb_norm=item_emb_norm, top_k=top_k,
    )

    for u, r, h in zip(
        uids.tolist(),
        cm["candidate_recall_per_user"].tolist(),
        cm["candidate_hitrate_per_user"].tolist(),
        strict=True,
    ):
        cand_per_user_rows.append({
            "split": split, "generator": gname, "pair_name": pair_name,
            "source_a": source_a or "", "source_b": source_b or "",
            "K1": K1 if K1 is not None else -1,
            "K2": K2 if K2 is not None else -1,
            "M": M, "uid": int(u),
            "candidate_recall": float(r),
            "candidate_hitrate": float(h),
        })

    ru = pu["user_ids"].cpu().numpy()
    rr = pu["recall"].cpu().numpy()
    rn = pu["ndcg"].cpu().numpy()
    for u, r, n in zip(ru.tolist(), rr.tolist(), rn.tolist(), strict=True):
        rerank_per_user_rows.append({
            "split": split, "generator": gname, "pair_name": pair_name,
            "source_a": source_a or "", "source_b": source_b or "",
            "K1": K1 if K1 is not None else -1,
            "K2": K2 if K2 is not None else -1,
            "M": M, "uid": int(u),
            "recall@10": float(r), "ndcg@10": float(n),
        })

    row: dict[str, object] = {
        "seed": seed,
        "split": split,
        "generator": gname,
        "pair_name": pair_name,
        "source_a": source_a or "",
        "source_b": source_b or "",
        "K1": K1 if K1 is not None else -1,
        "K2": K2 if K2 is not None else -1,
        "M": int(M),
        "effective_seen_policy": seen_policy,
        "candidate_recall@M": float(cm["candidate_recall_mean"]),
        "candidate_hitrate@M": float(cm["candidate_hitrate_mean"]),
        "candidate_coverage": float(cm["candidate_coverage"]),
        f"rerank_recall@{top_k}": float(rmetrics["recall"][top_k]),
        f"rerank_ndcg@{top_k}": float(rmetrics["ndcg"][top_k]),
        f"rerank_hitrate@{top_k}": float(rmetrics["hitrate"][top_k]),
        f"rerank_coverage@{top_k}": float(rmetrics["coverage"][top_k]),
    }
    row.update(tail)
    if split in full_metrics:
        row["ratio_ndcg10_to_full"] = (
            row[f"rerank_ndcg@{top_k}"] / full_metrics[split]["ndcg@10"]
        )
    summary_rows.append(row)
    logger.info(
        "  %s %-50s K1=%-4s K2=%-4s M=%-5d cand_rec@M=%.4f rerank_ndcg@10=%.4f",
        split, gname,
        str(K1) if K1 is not None else "-",
        str(K2) if K2 is not None else "-",
        M, row["candidate_recall@M"], row[f"rerank_ndcg@{top_k}"],
    )


if __name__ == "__main__":
    main()
