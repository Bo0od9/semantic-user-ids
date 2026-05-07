"""P3 — score-level ensemble: SASRec-ID + λ * semantic score."""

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

from src.data import (
    ARTIFACTS_DIR,
    SAVED_DIR,
    USER_VECTORS_DIR,
    build_targets,
    load_item_id_map,
    load_user_ids,
    resolve_split_parquet,
)
from src.metrics import Ranked, calc_metrics, per_user_primary
from src.retrieval import (
    build_prefix_groups,
    build_user_item_matrix,
    group_count_vector,
    is_self_in_group,
    loo_distinct_vector,
)
from src.sasrec.dataset import load_user_sequences

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

HSKMEANS_CODES_DIR = REPO_ROOT / "research" / "hskmeans" / "artifacts" / "user_codes"
OUT_ROOT = SAVED_DIR / "score_ensemble"

DEFAULT_LAMBDAS = (-0.2, -0.1, 0.0, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0)
DEFAULT_GATE_THRESHOLDS = (0, 5, 20, 100)
DEFAULT_M_CAND = 2000
DEFAULT_TOP_K = 10




def _build_uid_stable_permutation(
    user_ids_by_split: dict[str, np.ndarray],
    seed: int,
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



from src.utils.random_hash_codes import (
    _build_random_hash_codes,
    _build_uid_stable_random_hash_split_codes,
)




def topM_sasrec_candidates(
    z_users: np.ndarray,
    item_matrix: np.ndarray,
    M: int,
    batch_size: int = 256,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(candidates (n_users, M), scores (n_users, M))``."""
    n_users, _d = z_users.shape
    n_items = item_matrix.shape[0]
    assert M <= n_items
    out_items = np.zeros((n_users, M), dtype=np.int64)
    out_scores = np.zeros((n_users, M), dtype=np.float32)
    item_matrix_T = np.ascontiguousarray(item_matrix.T)
    for s in range(0, n_users, batch_size):
        e = min(s + batch_size, n_users)
        z_b = z_users[s:e]
        scores = z_b @ item_matrix_T
        neg = -scores
        if M >= n_items:
            order = np.argsort(neg, axis=1, kind="stable")
        else:
            part_idx = np.argpartition(neg, kth=M - 1, axis=1)[:, :M]
            part_neg = np.take_along_axis(neg, part_idx, axis=1)
            order_in_part = np.argsort(part_neg, axis=1, kind="stable")
            order = np.take_along_axis(part_idx, order_in_part, axis=1)
        topM_items = order
        topM_scores = np.take_along_axis(scores, topM_items, axis=1)
        primary = np.argsort(topM_items, axis=1, kind="stable")
        items_id_sorted = np.take_along_axis(topM_items, primary, axis=1)
        scores_id_sorted = np.take_along_axis(topM_scores, primary, axis=1)
        secondary = np.argsort(-scores_id_sorted, axis=1, kind="stable")
        sorted_items = np.take_along_axis(items_id_sorted, secondary, axis=1)
        sorted_scores = np.take_along_axis(scores_id_sorted, secondary, axis=1)
        out_items[s:e] = sorted_items.astype(np.int64)
        out_scores[s:e] = sorted_scores.astype(np.float32)
    return out_items, out_scores




def prefix_distinct_score(
    candidates: np.ndarray,
    query_codes: np.ndarray,
    prefix_groups: list[dict],
    M_distinct,
    depth: int,
    query_uids: np.ndarray,
    train_uid_to_idx: dict[int, int],
) -> tuple[np.ndarray, np.ndarray]:
    """LOO-corrected distinct popularity score on candidate items."""
    n_q, M = candidates.shape
    out = np.zeros((n_q, M), dtype=np.float32)
    sizes = np.zeros(n_q, dtype=np.int64)
    group_cache: dict[tuple[int, ...], tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for i in range(n_q):
        key = tuple(int(x) for x in query_codes[i, :depth])
        cached = group_cache.get(key)
        if cached is None:
            train_idx = prefix_groups[depth].get(key, np.empty(0, dtype=np.int64))
            sorted_idx = np.sort(train_idx) if train_idx.size > 0 else train_idx
            sg = group_count_vector(train_idx, M_distinct).astype(np.float32)
            cached = (train_idx, sorted_idx, sg)
            group_cache[key] = cached
        train_idx, sorted_idx, sg = cached
        self_idx = train_uid_to_idx.get(int(query_uids[i]))
        in_group = is_self_in_group(self_idx, sorted_idx)
        sizes[i] = int(train_idx.size - (1 if in_group else 0))
        sg_eff = (
            loo_distinct_vector(sg.astype(np.float64), sorted_idx, self_idx, M_distinct).astype(np.float32)
            if in_group
            else sg
        )
        out[i] = np.log1p(sg_eff[candidates[i]])
    return out, sizes


def adaptive_prefix_score(
    candidates: np.ndarray,
    query_codes: np.ndarray,
    prefix_groups: list[dict],
    M_distinct,
    query_uids: np.ndarray,
    train_uid_to_idx: dict[int, int],
    T_users: int = 20,
) -> tuple[np.ndarray, np.ndarray]:
    """Adaptive prefix with LOO: prefix-3 if post-LOO ``|group| ≥ T``, else"""
    n_q, M = candidates.shape
    D = query_codes.shape[1]
    out = np.zeros((n_q, M), dtype=np.float32)
    chosen_levels = np.zeros(n_q, dtype=np.int8)
    chosen_sizes = np.zeros(n_q, dtype=np.int64)

    global_distinct = np.asarray(M_distinct.sum(axis=0)).flatten().astype(np.float64)
    cache: dict[tuple[int, tuple[int, ...]], tuple[np.ndarray, np.ndarray, int]] = {}

    for i in range(n_q):
        self_idx = train_uid_to_idx.get(int(query_uids[i]))
        chosen_vec: np.ndarray | None = None
        chosen_lvl = 0
        chosen_size = 0
        for depth in (min(D, 3), 2, 1):
            key = tuple(int(x) for x in query_codes[i, :depth])
            ck = (depth, key)
            cv = cache.get(ck)
            if cv is None:
                train_idx = prefix_groups[depth].get(key, np.empty(0, dtype=np.int64))
                sorted_idx = np.sort(train_idx) if train_idx.size > 0 else train_idx
                sg = group_count_vector(train_idx, M_distinct)
                cv = (sorted_idx, sg, int(train_idx.size))
                cache[ck] = cv
            sorted_idx, sg, raw_size = cv
            in_group = is_self_in_group(self_idx, sorted_idx)
            eff_size = int(raw_size - (1 if in_group else 0))
            sg_eff = (
                loo_distinct_vector(sg, sorted_idx, self_idx, M_distinct)
                if in_group
                else sg
            )
            if eff_size >= T_users:
                chosen_vec = sg_eff
                chosen_lvl = depth
                chosen_size = eff_size
                break
            if chosen_vec is None and eff_size > 0:
                chosen_vec = sg_eff
                chosen_lvl = depth
                chosen_size = eff_size
        if chosen_vec is None:
            chosen_vec = global_distinct
            chosen_lvl = 0
            chosen_size = int(M_distinct.shape[0])
        chosen_levels[i] = np.int8(chosen_lvl)
        chosen_sizes[i] = chosen_size
        out[i] = np.log1p(chosen_vec[candidates[i]].astype(np.float32))
    return out, chosen_sizes




def codeonlymf_score(
    candidates: np.ndarray,
    codemf_run: str,
    query_split: str,
    query_uids: np.ndarray,
    device: str = "cpu",
) -> np.ndarray | None:
    """``score(u, i) = z_u^codemf @ v_i^codemf`` for items in the candidate set."""
    run_dir = SAVED_DIR / codemf_run
    ckpt = run_dir / "model_best.pth"
    cfg_path = run_dir / "config.yaml"
    if not ckpt.exists() or not cfg_path.exists():
        logger.warning(f"codemf run not found: {run_dir}")
        return None

    import yaml
    from src.codemf.model import CodeOnlyMF

    with open(cfg_path) as f:
        cfg = yaml.safe_load(f)

    rqvae_run = cfg["rqvae_run_name"].format() if "{" not in cfg["rqvae_run_name"] else None
    if rqvae_run is None:
        rqvae_run = (
            cfg["rqvae_run_name"]
            .replace("${model.D}", str(cfg["model"]["D"]))
            .replace("${model.K}", str(cfg["model"]["K"]))
            .replace("${trainer.seed}", str(cfg["trainer"]["seed"]))
        )

    codes_dir = ARTIFACTS_DIR / "user_codes" / rqvae_run
    sp_codes = np.load(codes_dir / f"{query_split}_codes.npy").astype(np.int64)
    sp_uids = np.load(codes_dir / f"{query_split}_user_ids.npy").astype(np.int64)
    assert np.array_equal(sp_uids, query_uids), (
        f"codemf {query_split}: code uids mismatch with query uids "
        f"({sp_uids.shape} vs {query_uids.shape})"
    )

    n_items_catalog = None
    state = torch.load(ckpt, map_location="cpu")
    msd = state["model_state_dict"]
    item_w = msd["item_encoder.emb.weight"]
    n_items_with_pad = int(item_w.shape[0])
    n_items_catalog = n_items_with_pad - 1
    d_model = int(item_w.shape[1])
    D = int(cfg["model"]["D"])
    K = int(cfg["model"]["K"])

    model = CodeOnlyMF(n_items=n_items_catalog, d_model=d_model, D=D, K=K)
    model.load_state_dict(msd)
    model.eval()
    model.to(device)

    with torch.no_grad():
        codes_t = torch.from_numpy(sp_codes).to(device)
        z_u = model.user_vector(codes_t).cpu().numpy().astype(np.float32)
        item_mat = model.item_matrix().cpu().numpy().astype(np.float32)

    n_q, M = candidates.shape
    out = np.zeros((n_q, M), dtype=np.float32)
    for s in range(0, n_q, 256):
        e = min(s + 256, n_q)
        z_b = z_u[s:e]
        cands_b = candidates[s:e]
        item_emb = item_mat[cands_b]
        out[s:e] = np.einsum("bd,bmd->bm", z_b, item_emb).astype(np.float32)
    return out




def zscore_per_user(scores: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    mu = scores.mean(axis=1, keepdims=True)
    sd = scores.std(axis=1, keepdims=True)
    sd = np.where(sd < eps, 1.0, sd)
    return ((scores - mu) / sd).astype(np.float32)




def topK_from_combined(
    candidates: np.ndarray,
    combined_scores: np.ndarray,
    k: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Top-K with tie-break by item_id ascending."""
    n_q, M = candidates.shape
    primary = np.argsort(candidates, axis=1, kind="stable")
    items_id_sorted = np.take_along_axis(candidates, primary, axis=1)
    scores_id_sorted = np.take_along_axis(combined_scores, primary, axis=1)
    secondary = np.argsort(-scores_id_sorted, axis=1, kind="stable")
    items_sorted = np.take_along_axis(items_id_sorted, secondary, axis=1)
    scores_sorted = np.take_along_axis(scores_id_sorted, secondary, axis=1)
    return items_sorted[:, :k].astype(np.int64), scores_sorted[:, :k].astype(np.float32)


def _ranked(uids: np.ndarray, items: np.ndarray, scores: np.ndarray, n_items: int) -> Ranked:
    return Ranked(
        user_ids=torch.from_numpy(uids.astype(np.int64)),
        item_ids=torch.from_numpy(items.astype(np.int64)),
        scores=torch.from_numpy(scores.astype(np.float32)),
        num_item_ids=int(n_items),
    )




def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--branching-tag", default="16-8-8")
    parser.add_argument("--min-cluster-size", type=int, default=5)
    parser.add_argument("--source-run", default=None,
                        help="не используется (оставлено для совместимости)")
    parser.add_argument("--sasrec-id-run", default=None,
                        help="run_name SASRec-ID; default = sasrec_id_seed{seed}")
    parser.add_argument("--codemf-run", default=None,
                        help="run_name CodeOnlyMF; default = codemf_3_7_seed{seed}")
    parser.add_argument("--split-set", default="full")
    parser.add_argument("--M-cand", type=int, default=DEFAULT_M_CAND,
                        help="size of SASRec candidate pool per user")
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
    parser.add_argument(
        "--code-variant",
        choices=["real", "permuted_uidstable", "random_hash_user"],
        default="real",
    )
    parser.add_argument("--permute-seed", type=int, default=None)
    parser.add_argument(
        "--lambdas",
        type=float,
        nargs="+",
        default=list(DEFAULT_LAMBDAS),
    )
    parser.add_argument(
        "--gate-thresholds",
        type=int,
        nargs="+",
        default=list(DEFAULT_GATE_THRESHOLDS),
        help="Список порогов T для confidence gating (0 = без gating).",
    )
    parser.add_argument("--include-codemf", action="store_true",
                        help="Добавить codemf semantic-score (real codes only)")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--hsk-run-name", default=None,
                        help="Override HSK run name (e.g. hskmeans_id_B16-8-8_m5_seed42)")
    parser.add_argument("--out-tag", default=None,
                        help="Output dir tag (e.g. 'id' → seed{seed}_id).")
    args = parser.parse_args()

    sasrec_run = args.sasrec_id_run or f"sasrec_id_seed{args.seed}"
    codemf_run = args.codemf_run or f"codemf_3_7_seed{args.seed}"
    sasrec_dir = ARTIFACTS_DIR / "user_vectors" / sasrec_run
    assert sasrec_dir.exists(), f"missing SASRec-ID artifacts: {sasrec_dir}"

    if args.hsk_run_name is not None:
        hsk_run = args.hsk_run_name
    else:
        hsk_run = f"hskmeans_B{args.branching_tag}_m{args.min_cluster_size}_seed{args.seed}"
    hsk_dir = HSKMEANS_CODES_DIR / hsk_run
    assert hsk_dir.exists(), f"missing hsk codes: {hsk_dir}"
    logger.info(f"sasrec={sasrec_run}, hsk={hsk_run}, codemf={codemf_run}")

    item_map = load_item_id_map()
    n_items = item_map.n_items

    train_seqs = load_user_sequences(
        [resolve_split_parquet(args.split_set, "train")], item_map
    )
    train_uids_sorted = np.asarray(sorted(train_seqs.keys()), dtype=np.int64)
    M_listens = build_user_item_matrix(train_seqs, train_uids_sorted, n_items)
    M_distinct = M_listens.copy()
    M_distinct.data = (M_distinct.data > 0).astype(np.int64)
    M_distinct.eliminate_zeros()
    del train_seqs, M_listens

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
        logger.info(f"applied permuted_uidstable (seed={permute_seed})")
    elif args.code_variant == "random_hash_user":
        permute_seed = args.permute_seed if args.permute_seed is not None else args.seed
        branching = tuple(int(x) for x in args.branching_tag.split("-"))
        assert train_codes.shape[1] == len(branching), (
            f"branching tag {args.branching_tag} ({len(branching)} levels) "
            f"does not match HSK code depth {train_codes.shape[1]}"
        )
        train_codes, rh_split_codes = _build_uid_stable_random_hash_split_codes(
            train_uids=train_codes_uids,
            split_uids={sp: raw_split_uids[sp] for sp in ("val", "test")},
            branching=branching,
            seed=permute_seed,
        )
        for sp in ("val", "test"):
            raw_split_codes[sp] = rh_split_codes[sp]
        logger.info(
            f"applied random_hash_user uid-stable (seed={permute_seed}, "
            f"branching={branching}); shared uid → code mapping across train/val/test"
        )

    prefix_groups = build_prefix_groups(train_codes, train_uids_sorted)
    train_uid_to_idx = {int(uid): i for i, uid in enumerate(train_uids_sorted)}
    for d in (1, 2, 3):
        sizes = np.asarray([g.size for g in prefix_groups[d].values()])
        logger.info(
            f"prefix-{d}: {len(prefix_groups[d])} групп, mean size={sizes.mean():.1f}"
        )

    item_matrix = np.load(sasrec_dir / "item_matrix.npy").astype(np.float32)
    assert item_matrix.shape[0] == n_items, (
        f"SASRec item_matrix has {item_matrix.shape[0]} items, expected {n_items}"
    )

    eval_data: dict[str, dict[str, object]] = {}
    for sp in ("val", "test"):
        sp_uids = load_user_ids(args.split_set, sp).cpu().numpy().astype(np.int64)
        targets = build_targets(args.split_set, sp, item_map, device="cpu")
        z_id = np.load(sasrec_dir / f"{sp}_vecs.npy").astype(np.float32)
        sas_uids = np.load(sasrec_dir / f"{sp}_user_ids.npy").astype(np.int64)
        assert np.array_equal(sas_uids, sp_uids), f"{sp}: SASRec-ID uid mismatch"
        sp_codes = raw_split_codes[sp]
        assert np.array_equal(raw_split_uids[sp], sp_uids), f"{sp}: HSK uid mismatch"
        eval_data[sp] = {
            "uids": sp_uids,
            "targets": targets,
            "z_id": z_id,
            "codes": sp_codes,
        }
        logger.info(f"{sp}: n_eval={sp_uids.shape[0]}")

    suffix = "" if args.code_variant == "real" else f"_{args.code_variant}"
    tag = f"_{args.out_tag}" if args.out_tag else ""
    out_dir = OUT_ROOT / f"seed{args.seed}{tag}{suffix}"
    out_dir.mkdir(parents=True, exist_ok=True)

    summary_rows: list[dict[str, object]] = []
    per_user_rows: list[dict[str, object]] = []
    metric_names = [f"{m}@{k}" for m in ("recall", "ndcg", "hitrate", "coverage")
                    for k in (args.top_k,)]

    for sp in ("val", "test"):
        uids = eval_data[sp]["uids"]                # type: ignore[index]
        targets = eval_data[sp]["targets"]          # type: ignore[index]
        z_id = eval_data[sp]["z_id"]                # type: ignore[index]
        codes = eval_data[sp]["codes"]              # type: ignore[index]

        logger.info(f"[{sp}] computing top-{args.M_cand} SASRec candidates...")
        candidates, sas_scores = topM_sasrec_candidates(
            z_id, item_matrix, M=args.M_cand, batch_size=256,
        )
        z_sas = zscore_per_user(sas_scores)

        logger.info(f"[{sp}] computing semantic scores...")
        sem_scores: dict[str, np.ndarray] = {}
        sem_group_size: dict[str, np.ndarray] = {}

        s_p2, sz_p2 = prefix_distinct_score(
            candidates, codes, prefix_groups, M_distinct, depth=2,
            query_uids=uids, train_uid_to_idx=train_uid_to_idx,
        )
        sem_scores["hsk_prefix2_distinct"] = s_p2
        sem_group_size["hsk_prefix2_distinct"] = sz_p2

        s_p3, sz_p3 = prefix_distinct_score(
            candidates, codes, prefix_groups, M_distinct, depth=3,
            query_uids=uids, train_uid_to_idx=train_uid_to_idx,
        )
        sem_scores["hsk_prefix3_distinct"] = s_p3
        sem_group_size["hsk_prefix3_distinct"] = sz_p3

        s_ad, sz_ad = adaptive_prefix_score(
            candidates, codes, prefix_groups, M_distinct,
            query_uids=uids, train_uid_to_idx=train_uid_to_idx,
            T_users=20,
        )
        sem_scores["hsk_adaptive_prefix"] = s_ad
        sem_group_size["hsk_adaptive_prefix"] = sz_ad

        if args.include_codemf and args.code_variant == "real":
            cmf = codeonlymf_score(candidates, codemf_run, sp, uids, device=args.device)
            if cmf is not None:
                sem_scores["codeonlymf"] = cmf
                sem_group_size["codeonlymf"] = sz_p3

        logger.info(
            f"[{sp}] sweeping {len(args.lambdas)} λ × "
            f"{len(sem_scores)} variants × {len(args.gate_thresholds)} gates..."
        )
        for var_name, sem in sem_scores.items():
            z_sem = zscore_per_user(sem)
            for T_gate in args.gate_thresholds:
                if T_gate == 0:
                    gate_mask = np.ones(uids.shape[0], dtype=np.float32)
                else:
                    gs = sem_group_size[var_name]
                    gate_mask = (gs >= T_gate).astype(np.float32)
                for lam in args.lambdas:
                    lam_u = lam * gate_mask
                    combined = z_sas + lam_u[:, None] * z_sem
                    items, scores = topK_from_combined(candidates, combined, k=args.top_k)
                    ranked = _ranked(uids, items, scores, n_items)
                    metrics = calc_metrics(
                        ranked, targets, metric_names, show_progress=False
                    )
                    pu = per_user_primary(ranked, targets, k=args.top_k, show_progress=False)
                    row = {
                        "seed": args.seed,
                        "code_variant": args.code_variant,
                        "split": sp,
                        "variant": var_name,
                        "T_gate": int(T_gate),
                        "lambda": float(lam),
                        "gated_frac": float(gate_mask.mean()),
                        "recall@10": float(metrics["recall"][args.top_k]),
                        "ndcg@10": float(metrics["ndcg"][args.top_k]),
                        "hitrate@10": float(metrics["hitrate"][args.top_k]),
                        "coverage@10": float(metrics["coverage"][args.top_k]),
                    }
                    summary_rows.append(row)

                    if T_gate == 0:
                        ru = pu["user_ids"].cpu().numpy()
                        rr = pu["recall"].cpu().numpy()
                        rn = pu["ndcg"].cpu().numpy()
                        for u, r, n in zip(
                            ru.tolist(), rr.tolist(), rn.tolist(), strict=True
                        ):
                            per_user_rows.append({
                                "split": sp, "variant": var_name,
                                "T_gate": int(T_gate),
                                "lambda": float(lam),
                                "uid": int(u),
                                "recall@10": float(r),
                                "ndcg@10": float(n),
                            })

        if sp == "val":
            df_val = pl.DataFrame(summary_rows).filter(pl.col("split") == "val")
            for var_name in sem_scores:
                sub = df_val.filter(
                    (pl.col("variant") == var_name) & (pl.col("T_gate") == 0)
                ).sort("ndcg@10", descending=True)
                if sub.height > 0:
                    best = sub.head(1).to_dicts()[0]
                    logger.info(
                        f"  best {var_name} (T=0): λ={best['lambda']} "
                        f"val NDCG@10={best['ndcg@10']:.4f}"
                    )

    pl.DataFrame(summary_rows).write_csv(out_dir / "summary.csv")
    pl.DataFrame(per_user_rows).write_parquet(out_dir / "per_user.parquet")

    cfg_dump = {k: (v if not isinstance(v, Path) else str(v)) for k, v in vars(args).items()}
    cfg_dump["sasrec_id_run"] = sasrec_run
    cfg_dump["hsk_run"] = hsk_run
    cfg_dump["codemf_run"] = codemf_run if args.include_codemf else None
    with open(out_dir / "config.json", "w", encoding="utf-8") as f:
        json.dump(cfg_dump, f, indent=2)
    logger.info(f"DONE. outputs → {out_dir}")


if __name__ == "__main__":
    main()
