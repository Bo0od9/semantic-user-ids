"""Retrieval evaluation for MI-PROTO-RQ codes."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
import torch

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))

from src.data import (  # noqa: E402
    ITEM_EMBEDDINGS_PARQUET,
    SAVED_DIR,
    build_targets,
    load_item_id_map,
    load_popularity,
    load_user_ids,
    resolve_split_parquet,
)
from src.metrics import Ranked, Targets, calc_metrics, per_user_primary  # noqa: E402
from src.retrieval import (  # noqa: E402
    build_prefix_groups,
    build_user_item_matrix,
    longest_prefix_match,
    rank_by_groups,
    top_k_with_tiebreak,
)
from src.sasrec.dataset import load_user_sequences  # noqa: E402

logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(levelname)s: %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger(__name__)

METRIC_NAMES = [f"{m}@{k}" for m in ("recall", "ndcg", "hitrate", "coverage") for k in (10, 100)]


def _ranked(user_ids: np.ndarray, items: np.ndarray, scores: np.ndarray, n_items: int) -> Ranked:
    return Ranked(
        user_ids=torch.from_numpy(user_ids.astype(np.int64)),
        item_ids=torch.from_numpy(items.astype(np.int64)),
        scores=torch.from_numpy(scores.astype(np.float32)),
        num_item_ids=int(n_items),
    )


def _matched_only(ranked: Ranked, targets: Targets, mask: np.ndarray, k: int = 10) -> dict[str, float]:
    pu = per_user_primary(ranked, targets, k=k, show_progress=False)
    r = pu["recall"].numpy().astype(np.float64)
    n = pu["ndcg"].numpy().astype(np.float64)
    if mask.sum() == 0:
        return {f"recall@{k}_matched": float("nan"), f"ndcg@{k}_matched": float("nan"), "n_matched": 0}
    return {
        f"recall@{k}_matched": float(r[mask].mean()),
        f"ndcg@{k}_matched": float(n[mask].mean()),
        "n_matched": int(mask.sum()),
    }


def _rows(method: str, split: str, metrics: dict[str, dict[int, float]], extra: dict) -> list[dict]:
    out = []
    for name, per_k in metrics.items():
        for k, v in per_k.items():
            out.append({"method": method, "split": split, "metric": name, "k": int(k),
                        "value": float(v), **extra})
    return out


def _drop_self(group: np.ndarray, uid: int, train_uid_to_idx: dict[int, int]) -> np.ndarray:
    self_idx = train_uid_to_idx.get(int(uid))
    if self_idx is None:
        return group
    return group[group != self_idx]


def _multi_interest_prefix_groups(
    query_codes_multi: np.ndarray,
    query_valid: np.ndarray,
    query_uids: np.ndarray,
    prefix_groups: list[dict[tuple[int, ...], np.ndarray]],
    train_uid_to_idx: dict[int, int],
    min_group_size: int = 1,
) -> tuple[list[np.ndarray], np.ndarray]:
    """For each query, union prefix-match hits across its K_int interests."""
    n_q, K_int, D = query_codes_multi.shape
    groups: list[np.ndarray] = []
    any_matched = np.zeros(n_q, dtype=bool)
    for i in range(n_q):
        q_uid = int(query_uids[i])
        pool: list[int] = []
        for k in range(K_int):
            if not query_valid[i, k]:
                continue
            code = query_codes_multi[i, k]
            match: np.ndarray = np.empty(0, dtype=np.int64)
            for lvl in range(D, 0, -1):
                prefix = tuple(int(x) for x in code[:lvl])
                g = prefix_groups[lvl].get(prefix, None)
                if g is None:
                    continue
                g = _drop_self(g, q_uid, train_uid_to_idx)
                if g.size >= min_group_size:
                    match = g
                    any_matched[i] = True
                    break
            pool.extend(match.tolist())
        groups.append(np.unique(np.asarray(pool, dtype=np.int64)) if pool else np.empty(0, dtype=np.int64))
    return groups, any_matched


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--artefact-dir", required=True, type=Path,
                        help="research/mi_proto/artifacts/<run_name>/")
    parser.add_argument("--split-set", default="full")
    parser.add_argument("--min-group-size", type=int, default=1)
    parser.add_argument("--out-dir", type=Path, default=None)
    args = parser.parse_args()

    art = args.artefact_dir
    out_dir = args.out_dir or (Path(__file__).resolve().parent.parent / "results")
    out_dir.mkdir(parents=True, exist_ok=True)

    with open(art / "extraction.json", encoding="utf-8") as f:
        meta = json.load(f)
    run_name = meta["out_name"]
    logger.info(f"Evaluating {run_name}")

    item_map = load_item_id_map()
    n_items = item_map.n_items

    pop = load_popularity(ITEM_EMBEDDINGS_PARQUET, item_map).cpu().numpy().astype(np.int64)
    fb_items, fb_scores = top_k_with_tiebreak(pop, k=100)

    train_seqs = load_user_sequences([resolve_split_parquet(args.split_set, "train")], item_map)
    train_uids_sorted = np.asarray(sorted(train_seqs.keys()), dtype=np.int64)
    train_uid_to_idx = {int(uid): i for i, uid in enumerate(train_uids_sorted)}
    M = build_user_item_matrix(train_seqs, train_uids_sorted, n_items)
    logger.info(f"user-item matrix nnz={M.nnz}, users={M.shape[0]}, items={M.shape[1]}")

    train_uids_art = np.load(art / "train_user_ids.npy").astype(np.int64)
    train_codes_primary = np.load(art / "train_codes_primary.npy").astype(np.int32)
    order = np.argsort(train_uids_art)
    train_uids_art_sorted = train_uids_art[order]
    train_codes_primary_sorted = train_codes_primary[order]
    assert np.array_equal(train_uids_art_sorted, train_uids_sorted), \
        "MI-PROTO train users must match train_seqs users"

    D = int(train_codes_primary_sorted.shape[1])
    prefix_groups = build_prefix_groups(train_codes_primary_sorted, train_uids_sorted)

    eval_splits: dict[str, dict] = {}
    for split in ("val", "test"):
        eval_splits[split] = {
            "uids": load_user_ids(args.split_set, split).cpu().numpy().astype(np.int64),
            "targets": build_targets(args.split_set, split, item_map, device="cpu"),
        }

    rows: list[dict] = []

    for split in ("val", "test"):
        uids = eval_splits[split]["uids"]
        n_q = uids.shape[0]
        items = np.tile(fb_items, (n_q, 1))
        scores = np.tile(fb_scores, (n_q, 1))
        metrics = calc_metrics(_ranked(uids, items, scores, n_items), eval_splits[split]["targets"], METRIC_NAMES, show_progress=False)
        rows.extend(_rows("popularity", split, metrics, {"variant": "MostPop", "run": "—"}))

    for split in ("val", "test"):
        split_uids = eval_splits[split]["uids"]
        split_codes = np.load(art / f"{split}_codes_primary.npy").astype(np.int32)
        split_uids_art = np.load(art / f"{split}_user_ids.npy").astype(np.int64)
        assert np.array_equal(split_uids, split_uids_art), f"{split} uid mismatch"

        groups_fm: list[np.ndarray] = []
        for i in range(len(split_uids)):
            key = tuple(int(x) for x in split_codes[i])
            g = prefix_groups[D].get(key, np.empty(0, dtype=np.int64))
            g = _drop_self(g, int(split_uids[i]), train_uid_to_idx)
            groups_fm.append(g)
        matched_fm = np.asarray([g.size > 0 for g in groups_fm])
        items, scores, n_fb = rank_by_groups(
            query_user_ids=split_uids, groups=groups_fm, user_item_matrix=M, k=100,
            fallback_top_k=(fb_items, fb_scores),
        )
        ranked = _ranked(split_uids, items, scores, n_items)
        metrics = calc_metrics(ranked, eval_splits[split]["targets"], METRIC_NAMES, show_progress=False)
        mo = _matched_only(ranked, eval_splits[split]["targets"], matched_fm, 10)
        rows.extend(_rows("full_match_primary", split, metrics,
                          {"variant": "primary", "run": run_name,
                           "empty_group_fraction": float(n_fb / len(split_uids)),
                           "recall@10_matched": mo["recall@10_matched"],
                           "ndcg@10_matched": mo["ndcg@10_matched"],
                           "n_matched": mo["n_matched"]}))
        logger.info(f"full_match_primary {split}: R@10={metrics['recall'][10]:.4f} "
                    f"matched_R@10={mo['recall@10_matched']:.4f} (n={mo['n_matched']})")

        rng = np.random.default_rng(int(meta["cfg"]["seed"]))
        perm = rng.permutation(len(train_uids_sorted))
        train_codes_shuf = train_codes_primary_sorted[perm]
        permuted_prefix_groups = build_prefix_groups(train_codes_shuf, train_uids_sorted)
        groups_pm: list[np.ndarray] = []
        for i in range(len(split_uids)):
            key = tuple(int(x) for x in split_codes[i])
            g = permuted_prefix_groups[D].get(key, np.empty(0, dtype=np.int64))
            g = _drop_self(g, int(split_uids[i]), train_uid_to_idx)
            groups_pm.append(g)
        matched_pm = np.asarray([g.size > 0 for g in groups_pm])
        items, scores, n_fb = rank_by_groups(
            query_user_ids=split_uids, groups=groups_pm, user_item_matrix=M, k=100,
            fallback_top_k=(fb_items, fb_scores),
        )
        ranked = _ranked(split_uids, items, scores, n_items)
        metrics = calc_metrics(ranked, eval_splits[split]["targets"], METRIC_NAMES, show_progress=False)
        mo = _matched_only(ranked, eval_splits[split]["targets"], matched_pm, 10)
        rows.extend(_rows("permuted_primary", split, metrics,
                          {"variant": "primary", "run": run_name,
                           "empty_group_fraction": float(n_fb / len(split_uids)),
                           "recall@10_matched": mo["recall@10_matched"],
                           "ndcg@10_matched": mo["ndcg@10_matched"],
                           "n_matched": mo["n_matched"]}))
        logger.info(f"permuted_primary   {split}: R@10={metrics['recall'][10]:.4f} "
                    f"matched_R@10={mo['recall@10_matched']:.4f}")

        groups_lp, levels = longest_prefix_match(
            query_codes=split_codes, query_user_ids=split_uids,
            prefix_groups=prefix_groups, train_uid_to_idx=train_uid_to_idx,
            min_group_size=int(args.min_group_size),
        )
        matched_lp = levels > 0
        items, scores, n_fb = rank_by_groups(
            query_user_ids=split_uids, groups=groups_lp, user_item_matrix=M, k=100,
            fallback_top_k=(fb_items, fb_scores),
        )
        ranked = _ranked(split_uids, items, scores, n_items)
        metrics = calc_metrics(ranked, eval_splits[split]["targets"], METRIC_NAMES, show_progress=False)
        mo = _matched_only(ranked, eval_splits[split]["targets"], matched_lp, 10)
        lvl_hist = Counter(int(l) for l in levels)
        rows.extend(_rows("prefix_match_primary", split, metrics,
                          {"variant": "primary", "run": run_name,
                           "empty_group_fraction": float(n_fb / len(split_uids)),
                           "recall@10_matched": mo["recall@10_matched"],
                           "ndcg@10_matched": mo["ndcg@10_matched"],
                           "n_matched": mo["n_matched"],
                           "level_hist": dict(lvl_hist)}))
        logger.info(f"prefix_match_primary {split}: R@10={metrics['recall'][10]:.4f} "
                    f"matched_R@10={mo['recall@10_matched']:.4f}  levels={dict(lvl_hist)}")

    for split in ("val", "test"):
        split_uids = eval_splits[split]["uids"]
        codes_multi = np.load(art / f"{split}_codes_multi.npy").astype(np.int32)
        valid_multi = np.load(art / f"{split}_valid.npy").astype(bool)
        assert codes_multi.shape[0] == len(split_uids)
        groups_mi, matched_mi = _multi_interest_prefix_groups(
            codes_multi, valid_multi, split_uids, prefix_groups, train_uid_to_idx,
            min_group_size=int(args.min_group_size),
        )
        items, scores, n_fb = rank_by_groups(
            query_user_ids=split_uids, groups=groups_mi, user_item_matrix=M, k=100,
            fallback_top_k=(fb_items, fb_scores),
        )
        ranked = _ranked(split_uids, items, scores, n_items)
        metrics = calc_metrics(ranked, eval_splits[split]["targets"], METRIC_NAMES, show_progress=False)
        mo = _matched_only(ranked, eval_splits[split]["targets"], matched_mi, 10)
        rows.extend(_rows("prefix_match_multi_union", split, metrics,
                          {"variant": "multi_union", "run": run_name,
                           "empty_group_fraction": float(n_fb / len(split_uids)),
                           "recall@10_matched": mo["recall@10_matched"],
                           "ndcg@10_matched": mo["ndcg@10_matched"],
                           "n_matched": mo["n_matched"]}))
        logger.info(f"multi_union        {split}: R@10={metrics['recall'][10]:.4f} "
                    f"matched_R@10={mo['recall@10_matched']:.4f}")

    df = pd.DataFrame(rows)
    out_csv = out_dir / f"retrieval_mi_proto_{run_name}.csv"
    df.to_csv(out_csv, index=False)

    wide = df.pivot_table(
        index=["method", "split", "variant"], columns=["metric", "k"], values="value", aggfunc="first"
    ).reset_index()
    wide.columns = [
        c if isinstance(c, str) else f"{c[0]}@{c[1]}"
        for c in wide.columns.to_flat_index()
    ]
    out_wide = out_dir / f"retrieval_mi_proto_{run_name}_summary.csv"
    wide.to_csv(out_wide, index=False)
    logger.info(f"saved: {out_csv}")
    logger.info(f"saved: {out_wide}")

    cols = ["method", "split", "variant", "recall@10", "ndcg@10", "recall@100", "ndcg@100",
            "empty_group_fraction", "recall@10_matched", "n_matched"]
    meta_rows: list[dict] = []
    for (method, split, variant), grp in df.groupby(["method", "split", "variant"]):
        row = {"method": method, "split": split, "variant": variant}
        for _, r in grp.iterrows():
            row[f"{r['metric']}@{r['k']}"] = r["value"]
        for extra_col in ("empty_group_fraction", "recall@10_matched", "n_matched"):
            if extra_col in grp.columns:
                val = grp[extra_col].dropna()
                if len(val):
                    row[extra_col] = val.iloc[0]
        meta_rows.append(row)
    summary = pd.DataFrame(meta_rows)
    have = [c for c in cols if c in summary.columns]
    print("\n=== MI-PROTO retrieval summary ===")
    print(summary[have].to_string(index=False, float_format=lambda v: f"{v:.5f}" if isinstance(v, float) else str(v)))


if __name__ == "__main__":
    main()
