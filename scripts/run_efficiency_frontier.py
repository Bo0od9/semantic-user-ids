"""Efficiency frontier and compatibility-prefix candidate generation."""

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
    SAVED_DIR,
    USER_VECTORS_DIR,
    build_targets,
    load_item_id_map,
    load_user_ids,
    resolve_split_parquet,
)
from src.metrics import (
    Ranked,
    calc_metrics,
    gini_at_k,
    intra_list_diversity_at_k,
    long_tail_recall_at_k,
    novelty_at_k,
    per_user_primary,
    popularity_quantile_mask,
)
from src.retrieval import (
    binarize_csr,
    build_prefix_groups,
    build_uid_stable_permutation,
    build_user_item_matrix,
    group_count_vector,
    is_self_in_group,
    items_sorted_from_counts,
    knn_neighbors,
    loo_count_vector,
    pad_to_M,
    pad_to_M_excluding,
    score_candidates,
    topM_global,
    top_k_with_tiebreak,
)
from src.retrieval.compat_candidates import (
    _build_group_pop_index,
    apply_in_memory_controls,
    gen_compat_prefix_pop,
    load_compat_pack,
)
from src.sasrec.dataset import load_user_sequences

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

HSKMEANS_CODES_DIR = REPO_ROOT / "research" / "hskmeans" / "artifacts" / "user_codes"
ITEM_CODES_DIR = REPO_ROOT / "artifacts" / "item_codes"
COMPAT_DIR = REPO_ROOT / "artifacts" / "compatibility"
OUT_ROOT = SAVED_DIR / "efficiency_frontier"

DEFAULT_M_LIST = [50, 100, 200, 500, 1000, 2000, 5000, 10000]
DEFAULT_KNN_NEIGHBORS = 50
DEFAULT_VARIANTS = (
    "real",
    "compat_permuted_user",
    "compat_permuted_item",
    "compat_random_hash_item",
    "compat_random_hash_user",
)




def _seen_set_for_row(csr: csr_matrix, row: int) -> set[int]:
    """Per-user seen-item set from a CSR row (cheap, no full slice)."""
    s = int(csr.indptr[row])
    e = int(csr.indptr[row + 1])
    if s == e:
        return set()
    return set(int(x) for x in csr.indices[s:e].tolist())


def gen_global_pop(
    n_q: int,
    M: int,
    fallback_top: np.ndarray,
    *,
    exclude_seen: bool = False,
    user_seen_csr: csr_matrix | None = None,
    n_items: int | None = None,
) -> np.ndarray:
    if not exclude_seen or user_seen_csr is None:
        row = topM_global(fallback_top, M)
        return np.tile(row, (n_q, 1))
    if n_items is None:
        n_items = int(user_seen_csr.shape[1])
    out = np.zeros((n_q, M), dtype=np.int64)
    fb = fallback_top.astype(np.int64)
    for i in range(n_q):
        forbidden = _seen_set_for_row(user_seen_csr, i)
        if not forbidden:
            out[i] = topM_global(fb, M)
        else:
            out[i] = pad_to_M_excluding(
                np.empty(0, dtype=np.int64), fb, M,
                n_items=n_items, forbidden=forbidden,
            )
    return out


def gen_prefix(
    split_codes: np.ndarray,
    prefix_groups: list[dict[tuple[int, ...], np.ndarray]],
    M_distinct: csr_matrix,
    depth: int,
    M: int,
    fallback_top: np.ndarray,
    query_uids: np.ndarray,
    train_uid_to_idx: dict[int, int],
    *,
    exclude_seen: bool = False,
    user_seen_csr: csr_matrix | None = None,
) -> np.ndarray:
    """Per-query prefix-pop with leave-one-user-out (mirror of P1 ``gen_prefix``)."""
    n_q = split_codes.shape[0]
    out = np.zeros((n_q, M), dtype=np.int64)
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
        if not is_self_in_group(self_idx, sorted_g):
            cached = non_member_sorted.get(key)
            if cached is None:
                cached = items_sorted_from_counts(counts)
                non_member_sorted[key] = cached
            raw = cached
        else:
            loo_counts = loo_count_vector(counts, sorted_g, self_idx, M_distinct)
            raw = items_sorted_from_counts(loo_counts)
        if exclude_seen and user_seen_csr is not None:
            forbidden = _seen_set_for_row(user_seen_csr, i)
            if forbidden:
                out[i] = pad_to_M_excluding(
                    raw, fallback_top, M,
                    n_items=n_items, forbidden=forbidden,
                )
                continue
        out[i] = pad_to_M(raw, fallback_top, M, n_items=n_items)
    return out


def gen_continuous_knn(
    z_query: np.ndarray,
    z_train: np.ndarray,
    train_uids_sorted: np.ndarray,
    query_uids: np.ndarray,
    n_neighbors: int,
    M_distinct: csr_matrix,
    M: int,
    fallback_top: np.ndarray,
    *,
    exclude_seen: bool = False,
    user_seen_csr: csr_matrix | None = None,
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
    n_items = M_distinct.shape[1]
    out = np.zeros((n_q, M), dtype=np.int64)
    for i in range(n_q):
        forbidden: set[int] | None = None
        if exclude_seen and user_seen_csr is not None:
            f = _seen_set_for_row(user_seen_csr, i)
            forbidden = f if f else None
        if neigh[i].size == 0:
            if forbidden:
                out[i] = pad_to_M_excluding(
                    np.empty(0, dtype=np.int64), fallback_top, M,
                    n_items=n_items, forbidden=forbidden,
                )
            else:
                out[i] = topM_global(fallback_top, M)
            continue
        counts = np.asarray(M_distinct[neigh[i]].sum(axis=0)).flatten()
        primary = items_sorted_from_counts(counts)
        if forbidden:
            out[i] = pad_to_M_excluding(
                primary, fallback_top, M,
                n_items=n_items, forbidden=forbidden,
            )
        else:
            out[i] = pad_to_M(primary, fallback_top, M, n_items=n_items)
    return out




def candidate_metrics(
    candidates: np.ndarray,
    targets_by_uid: dict[int, set[int]],
    uids: np.ndarray,
    n_items: int,
) -> dict[str, np.ndarray | float]:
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
        cand_set = set(int(x) for x in candidates[i].tolist())
        hits = sum(1 for t in tgt if t in cand_set)
        rec[i] = hits / len(tgt)
        hit[i] = 1.0 if hits > 0 else 0.0
        unique_items.update(cand_set)
    return {
        "candidate_recall_per_user": rec.astype(np.float32),
        "candidate_hitrate_per_user": hit.astype(np.float32),
        "candidate_recall_mean": float(rec[target_lens > 0].mean()) if (target_lens > 0).any() else 0.0,
        "candidate_hitrate_mean": float(hit[target_lens > 0].mean()) if (target_lens > 0).any() else 0.0,
        "candidate_coverage": float(len(unique_items)) / float(n_items),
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




def _build_cohort(
    split_set: str,
) -> tuple[np.ndarray, dict[int, int]]:
    """Return ``(all_uids_sorted_asc, uid → row in all_uids)``."""
    train_uids = load_user_ids(split_set, "train").cpu().numpy().astype(np.int64)
    val_uids = load_user_ids(split_set, "val").cpu().numpy().astype(np.int64)
    test_uids = load_user_ids(split_set, "test").cpu().numpy().astype(np.int64)
    all_uids = np.array(sorted(set(train_uids.tolist()) | set(val_uids.tolist()) | set(test_uids.tolist())), dtype=np.int64)
    uid_to_row = {int(u): i for i, u in enumerate(all_uids)}
    return all_uids, uid_to_row


def _hsk_codes_for_cohort(
    hsk_run_dir: Path,
    all_uids: np.ndarray,
    uid_to_row: dict[int, int],
) -> np.ndarray:
    """Stack train/val/test HSK codes into ``(len(all_uids), D)`` ordered by all_uids."""
    code_by_uid: dict[int, np.ndarray] = {}
    D: int | None = None
    for split in ("train", "val", "test"):
        codes_path = hsk_run_dir / f"{split}_codes.npy"
        uids_path = hsk_run_dir / f"{split}_user_ids.npy"
        if not (codes_path.exists() and uids_path.exists()):
            continue
        codes = np.load(codes_path).astype(np.int64)
        uids = np.load(uids_path).astype(np.int64)
        if D is None:
            D = int(codes.shape[1])
        for uid, code in zip(uids.tolist(), codes, strict=True):
            if int(uid) not in code_by_uid:
                code_by_uid[int(uid)] = code
    if D is None:
        raise RuntimeError(f"No HSK codes in {hsk_run_dir}")
    out = np.zeros((all_uids.shape[0], D), dtype=np.int64)
    missing = 0
    for i, uid in enumerate(all_uids.tolist()):
        if int(uid) in code_by_uid:
            out[i] = code_by_uid[int(uid)]
        else:
            missing += 1
    if missing > 0:
        logger.warning("HSK codes missing for %d / %d cohort uids; default to zero code", missing, all_uids.shape[0])
    return out


def _build_cohort_listens(
    train_seqs: dict[int, np.ndarray],
    train_uids_sorted: np.ndarray,
    all_uids: np.ndarray,
    uid_to_row: dict[int, int],
    n_items: int,
) -> csr_matrix:
    """Build CSR ``(len(all_uids), n_items)`` listens — zeros for non-train users."""
    train_M = build_user_item_matrix(train_seqs, train_uids_sorted, n_items)
    train_uid_to_cohort_row = np.array(
        [int(uid_to_row.get(int(uid), -1)) for uid in train_uids_sorted.tolist()],
        dtype=np.int64,
    )
    coo = train_M.tocoo()
    new_rows = train_uid_to_cohort_row[coo.row]
    valid_mask = new_rows >= 0
    return csr_matrix(
        (
            coo.data[valid_mask].astype(np.float64),
            (new_rows[valid_mask], coo.col[valid_mask]),
        ),
        shape=(all_uids.shape[0], n_items),
    )




def _tail_metrics(
    ranked: Ranked,
    targets,
    is_tail_item: np.ndarray,
    distinct_pop: np.ndarray,
    item_emb_norm: np.ndarray,
    top_k: int,
) -> dict[str, float]:
    """Compute long_tail_recall, item_coverage, novelty, diversity, gini @ top_k."""
    lt = long_tail_recall_at_k(ranked, targets, is_tail_item, ks=[top_k])
    nov = novelty_at_k(ranked, distinct_pop, ks=[top_k])
    div = intra_list_diversity_at_k(ranked, item_emb_norm, ks=[top_k])
    gini = gini_at_k(ranked, ks=[top_k])
    return {
        f"long_tail_recall@{top_k}": float(lt[top_k]),
        f"novelty@{top_k}": float(nov[top_k]),
        f"intra_list_diversity@{top_k}": float(div[top_k]),
        f"gini@{top_k}": float(gini[top_k]),
    }




def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--branching-tag", default="16-8-8")
    parser.add_argument("--min-cluster-size", type=int, default=5)
    parser.add_argument("--du", type=int, default=3, help="user prefix depth for compat lookup")
    parser.add_argument("--di", type=int, default=3, help="item prefix depth for compat lookup")
    parser.add_argument("--source-run", default="sasrec_content_seed42_mean",
                        help="run_name SASRec-Content для z_u^content (kNN-генератор)")
    parser.add_argument("--sasrec-id-run", default=None,
                        help="run_name SASRec-ID для reranker; default = sasrec_id_seed{seed}")
    parser.add_argument("--split-set", default="full")
    parser.add_argument("--M-list", type=int, nargs="+", default=DEFAULT_M_LIST)
    parser.add_argument("--knn-neighbors", type=int, default=DEFAULT_KNN_NEIGHBORS)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--variants", nargs="+", default=list(DEFAULT_VARIANTS),
                        help="compat variants to evaluate (subset of DEFAULT_VARIANTS)")
    parser.add_argument("--include-permuted-uidstable-prefix", action="store_true",
                        help="Also evaluate hsk_prefix3 with classic permuted_uidstable control.")
    parser.add_argument("--out-tag", default=None,
                        help="Suffix for output dir (default: empty)")
    parser.add_argument(
        "--user-codes-run", default=None,
        help=("Override user-side HSK run name. Default = "
              "'hskmeans_B<branching>_m<min_cluster_size>_seed<seed>'. "
              "Sprint 5 graph substrate: 'hsk_n2v_user_B16-8-8_m5_seed42' or "
              "'louvain_user_D3_seed42'."),
    )
    parser.add_argument(
        "--item-codes-run", default=None,
        help=("Override item-side codes run name. Default = "
              "'hsk_content_B<branching>_m<min_cluster_size>_seed<seed>'. "
              "Sprint 5: 'hsk_n2v_item_B16-8-8_m5_seed42' or 'louvain_item_D3_seed42'."),
    )
    parser.add_argument(
        "--compat-run", default=None,
        help="Override compat tables run name. Default = 'hsk_user_x_hsk_item_seed<seed>'.",
    )
    parser.add_argument(
        "--out-subdir", default="efficiency_frontier",
        help=("Output subdir under saved/ (default: efficiency_frontier). "
              "Sprint 5: use 'efficiency_frontier_n2v' / 'efficiency_frontier_louvain' "
              "to keep substrate runs separate from Sprint 3 baseline."),
    )
    parser.add_argument(
        "--seen-policy",
        choices=["keep_seen", "exclude_seen"],
        default="keep_seen",
        help=(
            "Unified seen-item filter applied to ALL candidate generators "
            "(global_pop, hsk_prefix*, continuous_knn, compat_prefix_pop_*). "
            "After Block C+ fix this flag is honored uniformly: under "
            "'keep_seen' все генераторы возвращают seen-items, под "
            "'exclude_seen' все маскируют. compat_prefix_pop_real_noloo — "
            "ортогональный exploratory variant (use_loo=False), он "
            "наследует тот же seen-policy, что и остальные compat-варианты."
        ),
    )
    args = parser.parse_args()
    exclude_seen_global = args.seen_policy == "exclude_seen"

    sasrec_run = args.sasrec_id_run or f"sasrec_id_seed{args.seed}"
    sasrec_dir = REPO_ROOT / "artifacts" / "user_vectors" / sasrec_run
    assert sasrec_dir.exists(), f"missing SASRec-ID artifacts: {sasrec_dir}"
    logger.info("sasrec-id run: %s", sasrec_run)

    hsk_run = args.user_codes_run or (
        f"hskmeans_B{args.branching_tag}_m{args.min_cluster_size}_seed{args.seed}"
    )
    hsk_dir = HSKMEANS_CODES_DIR / hsk_run
    assert hsk_dir.exists(), f"missing hsk user codes: {hsk_dir}"
    item_run = args.item_codes_run or (
        f"hsk_content_B{args.branching_tag}_m{args.min_cluster_size}_seed{args.seed}"
    )
    item_codes_dir = ITEM_CODES_DIR / item_run
    assert item_codes_dir.exists(), f"missing hsk item codes: {item_codes_dir}"
    compat_run = args.compat_run or f"hsk_user_x_hsk_item_seed{args.seed}"
    compat_dir = COMPAT_DIR / compat_run
    assert compat_dir.exists(), f"missing compat tables: {compat_dir}"
    logger.info("hsk_run=%s item_codes_run=%s compat_run=%s", hsk_run, item_run, compat_run)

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
    logger.info("catalog: n_items=%d, train cohort=%d users", n_items, train_uids_sorted.shape[0])

    is_tail_item = popularity_quantile_mask(distinct_pop, q_low=0.0, q_high=0.25)
    logger.info("tail items (bottom 25%% pop): %d / %d", int(is_tail_item.sum()), n_items)

    train_codes = np.load(hsk_dir / "train_codes.npy").astype(np.int64)
    train_codes_uids = np.load(hsk_dir / "train_user_ids.npy").astype(np.int64)
    assert np.array_equal(train_codes_uids, train_uids_sorted), "HSK train uids != train cohort"
    raw_split_codes: dict[str, np.ndarray] = {}
    raw_split_uids: dict[str, np.ndarray] = {}
    for sp in ("val", "test"):
        raw_split_codes[sp] = np.load(hsk_dir / f"{sp}_codes.npy").astype(np.int64)
        raw_split_uids[sp] = np.load(hsk_dir / f"{sp}_user_ids.npy").astype(np.int64)

    prefix_groups_real = build_prefix_groups(train_codes, train_uids_sorted)
    train_uid_to_idx = {int(uid): i for i, uid in enumerate(train_uids_sorted)}

    train_codes_permuted = train_codes.copy()
    raw_split_codes_permuted = {sp: arr.copy() for sp, arr in raw_split_codes.items()}
    if args.include_permuted_uidstable_prefix:
        donor_map = build_uid_stable_permutation(
            {
                "train": train_uids_sorted,
                "val": raw_split_uids["val"],
                "test": raw_split_uids["test"],
            },
            seed=args.seed,
        )
        train_code_by_uid = {int(uid): train_codes[i] for i, uid in enumerate(train_uids_sorted)}
        train_codes_permuted = np.stack(
            [train_code_by_uid[donor_map[int(uid)]] for uid in train_uids_sorted], axis=0
        )
        for sp in ("val", "test"):
            sp_uids = raw_split_uids[sp]
            sp_code_by_uid = {int(uid): raw_split_codes[sp][i] for i, uid in enumerate(sp_uids)}
            raw_split_codes_permuted[sp] = np.stack(
                [sp_code_by_uid[donor_map[int(uid)]] for uid in sp_uids], axis=0
            )
    prefix_groups_permuted = (
        build_prefix_groups(train_codes_permuted, train_uids_sorted)
        if args.include_permuted_uidstable_prefix else None
    )

    all_uids, uid_to_row = _build_cohort(args.split_set)
    user_codes_hsk_cohort = _hsk_codes_for_cohort(hsk_dir, all_uids, uid_to_row)
    cohort_listens = _build_cohort_listens(
        train_seqs, train_uids_sorted, all_uids, uid_to_row, n_items
    )
    logger.info("cohort union: %d users (train + val + test)", all_uids.shape[0])

    compat_pack_real = load_compat_pack(
        compat_dir=compat_dir,
        du=args.du,
        di=args.di,
        user_codes_hsk=user_codes_hsk_cohort,
        user_listens_csr=cohort_listens,
        n_items=n_items,
    )

    item_matrix = np.load(sasrec_dir / "item_matrix.npy").astype(np.float32)
    item_emb_norm = item_matrix / (np.linalg.norm(item_matrix, axis=1, keepdims=True) + 1e-8)

    src_dir = USER_VECTORS_DIR / args.source_run
    z_content_train = np.load(src_dir / "train_vecs.npy").astype(np.float32)
    src_train_uids = np.load(src_dir / "train_user_ids.npy").astype(np.int64)
    assert np.array_equal(src_train_uids, train_uids_sorted), (
        "source-run train uids != train cohort"
    )

    eval_data: dict[str, dict[str, object]] = {}
    for sp in ("val", "test"):
        sp_uids = load_user_ids(args.split_set, sp).cpu().numpy().astype(np.int64)
        targets = build_targets(args.split_set, sp, item_id_map, device="cpu")
        targets_by_uid: dict[int, set[int]] = {}
        for u, items in zip(targets.user_ids.cpu().numpy().tolist(), targets.item_ids):
            targets_by_uid[int(u)] = set(int(x) for x in items.cpu().numpy().tolist())

        sp_codes = raw_split_codes[sp]
        sp_codes_permuted = raw_split_codes_permuted[sp]
        sp_code_uids = raw_split_uids[sp]
        assert np.array_equal(sp_code_uids, sp_uids), f"{sp}: code uid mismatch"

        z_q_content = np.load(src_dir / f"{sp}_vecs.npy").astype(np.float32)
        z_q_id = np.load(sasrec_dir / f"{sp}_vecs.npy").astype(np.float32)
        sas_uids = np.load(sasrec_dir / f"{sp}_user_ids.npy").astype(np.int64)
        assert np.array_equal(sas_uids, sp_uids), f"{sp}: SASRec-ID uid mismatch"

        cohort_rows = np.array(
            [uid_to_row[int(u)] for u in sp_uids.tolist()], dtype=np.int64
        )
        sp_user_seen_csr = cohort_listens[cohort_rows]

        eval_data[sp] = {
            "uids": sp_uids,
            "targets": targets,
            "targets_by_uid": targets_by_uid,
            "codes_real": sp_codes,
            "codes_permuted": sp_codes_permuted,
            "z_content": z_q_content,
            "z_id": z_q_id,
            "cohort_rows": cohort_rows,
            "user_seen_csr": sp_user_seen_csr,
        }
        logger.info("%s: n_query=%d", sp, sp_uids.shape[0])

    tag = f"_{args.out_tag}" if args.out_tag else ""
    out_root = SAVED_DIR / args.out_subdir
    out_dir = out_root / f"seed{args.seed}{tag}"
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
        logger.info("loaded full-catalog SASRec-ID metrics: %s", full_metrics)

    summary_rows: list[dict[str, object]] = []
    cand_per_user_rows: list[dict[str, object]] = []
    rerank_per_user_rows: list[dict[str, object]] = []

    metric_names = [f"{m}@{k}" for m in ("recall", "ndcg", "hitrate", "coverage") for k in (args.top_k,)]

    compat_packs: dict[str, object] = {}
    group_pop_indexes: dict[str, object] = {}
    for variant in args.variants:
        pack_mode = variant[len("compat_"):] if variant.startswith("compat_") else variant
        if pack_mode == "real":
            compat_packs[variant] = compat_pack_real
        else:
            compat_packs[variant] = apply_in_memory_controls(
                compat_pack_real, pack_mode, seed=args.seed
            )
        group_pop_indexes[variant] = _build_group_pop_index(
            compat_packs[variant], distinct_pop
        )
        logger.info("compat variant %s (mode=%s) ready", variant, pack_mode)

    for sp in ("val", "test"):
        uids = eval_data[sp]["uids"]                  # type: ignore[index]
        targets = eval_data[sp]["targets"]            # type: ignore[index]
        targets_by_uid = eval_data[sp]["targets_by_uid"]  # type: ignore[index]
        codes_real = eval_data[sp]["codes_real"]      # type: ignore[index]
        codes_permuted = eval_data[sp]["codes_permuted"]  # type: ignore[index]
        z_content = eval_data[sp]["z_content"]        # type: ignore[index]
        z_id = eval_data[sp]["z_id"]                  # type: ignore[index]
        cohort_rows = eval_data[sp]["cohort_rows"]    # type: ignore[index]
        sp_user_seen_csr = eval_data[sp]["user_seen_csr"]  # type: ignore[index]

        for M in args.M_list:
            generators: dict[str, np.ndarray] = {}

            generators["global_pop"] = gen_global_pop(
                uids.shape[0], M, fb_distinct_top,
                exclude_seen=exclude_seen_global,
                user_seen_csr=sp_user_seen_csr if exclude_seen_global else None,
                n_items=n_items,
            )

            generators["hsk_prefix3_distinct_real"] = gen_prefix(
                codes_real, prefix_groups_real, M_distinct,
                depth=3, M=M, fallback_top=fb_distinct_top,
                query_uids=uids, train_uid_to_idx=train_uid_to_idx,
                exclude_seen=exclude_seen_global,
                user_seen_csr=sp_user_seen_csr if exclude_seen_global else None,
            )
            if args.include_permuted_uidstable_prefix:
                generators["hsk_prefix3_distinct_permuted_uidstable"] = gen_prefix(
                    codes_permuted, prefix_groups_permuted, M_distinct,
                    depth=3, M=M, fallback_top=fb_distinct_top,
                    query_uids=uids, train_uid_to_idx=train_uid_to_idx,
                    exclude_seen=exclude_seen_global,
                    user_seen_csr=sp_user_seen_csr if exclude_seen_global else None,
                )

            generators["continuous_knn"] = gen_continuous_knn(
                z_content, z_content_train, train_uids_sorted, uids,
                n_neighbors=args.knn_neighbors, M_distinct=M_distinct,
                M=M, fallback_top=fb_distinct_top,
                exclude_seen=exclude_seen_global,
                user_seen_csr=sp_user_seen_csr if exclude_seen_global else None,
            )

            for variant in args.variants:
                pack = compat_packs[variant]
                pop_idx = group_pop_indexes[variant]
                generators[f"compat_prefix_pop_{variant}"] = gen_compat_prefix_pop(
                    pack=pack,
                    query_user_rows=cohort_rows,
                    distinct_pop=distinct_pop,
                    M=M,
                    fallback_top=fb_distinct_top,
                    n_items=n_items,
                    group_pop_index=pop_idx,
                    use_loo=True,
                    exclude_seen=exclude_seen_global,
                    user_seen_csr=cohort_listens if exclude_seen_global else None,
                )
                if variant == "real":
                    generators["compat_prefix_pop_real_noloo"] = gen_compat_prefix_pop(
                        pack=pack,
                        query_user_rows=cohort_rows,
                        distinct_pop=distinct_pop,
                        M=M,
                        fallback_top=fb_distinct_top,
                        n_items=n_items,
                        group_pop_index=pop_idx,
                        use_loo=False,
                        exclude_seen=exclude_seen_global,
                        user_seen_csr=cohort_listens if exclude_seen_global else None,
                    )

            for gname, cands in generators.items():
                cm = candidate_metrics(cands, targets_by_uid, uids, n_items=n_items)
                items, scores = score_candidates(cands, z_id, item_matrix, top_k=args.top_k)
                ranked = _ranked_from(uids, items, scores, n_items)
                rmetrics = calc_metrics(ranked, targets, metric_names, show_progress=False)
                pu = per_user_primary(ranked, targets, k=args.top_k, show_progress=False)
                tail = _tail_metrics(
                    ranked, targets,
                    is_tail_item=is_tail_item,
                    distinct_pop=distinct_pop,
                    item_emb_norm=item_emb_norm,
                    top_k=args.top_k,
                )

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

                eff_seen_policy = args.seen_policy

                row: dict[str, object] = {
                    "seed": args.seed,
                    "split": sp,
                    "generator": gname,
                    "M": int(M),
                    "effective_seen_policy": eff_seen_policy,
                    "candidate_recall@M": float(cm["candidate_recall_mean"]),
                    "candidate_hitrate@M": float(cm["candidate_hitrate_mean"]),
                    "candidate_coverage": float(cm["candidate_coverage"]),
                    f"rerank_recall@{args.top_k}": float(rmetrics["recall"][args.top_k]),
                    f"rerank_ndcg@{args.top_k}": float(rmetrics["ndcg"][args.top_k]),
                    f"rerank_hitrate@{args.top_k}": float(rmetrics["hitrate"][args.top_k]),
                    f"rerank_coverage@{args.top_k}": float(rmetrics["coverage"][args.top_k]),
                }
                row.update(tail)
                if sp in full_metrics:
                    row["ratio_ndcg10_to_full"] = (
                        row[f"rerank_ndcg@{args.top_k}"] / full_metrics[sp]["ndcg@10"]
                    )
                summary_rows.append(row)
                logger.info(
                    "  %s %-40s M=%-5d cand_rec@M=%.4f rerank_ndcg@10=%.4f tail_rec=%.4f nov=%.4f div=%.4f",
                    sp, gname, M,
                    row["candidate_recall@M"],
                    row[f"rerank_ndcg@{args.top_k}"],
                    row[f"long_tail_recall@{args.top_k}"],
                    row[f"novelty@{args.top_k}"],
                    row[f"intra_list_diversity@{args.top_k}"],
                )

    pl.DataFrame(summary_rows).write_csv(out_dir / "summary.csv")
    pl.DataFrame(rerank_per_user_rows).write_parquet(out_dir / "per_user.parquet")
    pl.DataFrame(cand_per_user_rows).write_parquet(out_dir / "candidate_per_user.parquet")
    cfg_dump = vars(args).copy()
    cfg_dump["sasrec_id_run"] = sasrec_run
    cfg_dump["full_metrics"] = full_metrics
    cfg_dump["compat_run"] = compat_run
    cfg_dump["item_codes_run"] = item_run
    cfg_dump["hsk_run"] = hsk_run
    with open(out_dir / "config.json", "w", encoding="utf-8") as f:
        json.dump(cfg_dump, f, indent=2)
    logger.info("DONE → %s", out_dir)


if __name__ == "__main__":
    main()
