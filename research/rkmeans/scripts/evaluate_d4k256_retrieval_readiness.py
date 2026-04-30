"""Retrieval sanity check for D4 K256 semantic IDs."""

from __future__ import annotations

import argparse
import gc
import json
import logging
import sys
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402
import torch  # noqa: E402

from src.data import (  # noqa: E402
    ARTIFACTS_DIR,
    ITEM_EMBEDDINGS_PARQUET,
    SAVED_DIR,
    USER_VECTORS_DIR,
    build_targets,
    load_item_id_map,
    load_popularity,
    load_user_ids,
    resolve_split_parquet,
)
from src.metrics import Ranked, calc_metrics  # noqa: E402
from src.retrieval import (  # noqa: E402
    build_prefix_groups,
    build_user_item_matrix,
    knn_neighbors,
    longest_prefix_match,
    rank_by_groups,
    top_k_with_tiebreak,
)
from src.sasrec.dataset import load_user_sequences  # noqa: E402


logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

RESULTS_DIR = REPO_ROOT / "research" / "rkmeans" / "results"
OUT_CSV = RESULTS_DIR / "semantic_id_retrieval_check.csv"
OUT_SUMMARY = RESULTS_DIR / "semantic_id_retrieval_check_summary.csv"
OUT_MD = RESULTS_DIR / "semantic_id_retrieval_check.md"
METRIC_NAMES = [f"{m}@{k}" for m in ("recall", "ndcg", "hitrate", "coverage") for k in (10, 100)]


@dataclass(frozen=True)
class Candidate:
    tokenizer: str
    run_template: str
    saved_dir: Path
    codes_dir: Path

    def run_name(self, seed: int) -> str:
        return self.run_template.format(seed=seed)


CANDIDATES = (
    Candidate(
        tokenizer="rqvae",
        run_template="rqvae_D4_K256_seed{seed}",
        saved_dir=SAVED_DIR,
        codes_dir=ARTIFACTS_DIR / "user_codes",
    ),
    Candidate(
        tokenizer="rkmeans",
        run_template="rkmeans_D4_K256_seed{seed}",
        saved_dir=REPO_ROOT / "research" / "rkmeans" / "saved",
        codes_dir=REPO_ROOT / "research" / "rkmeans" / "artifacts" / "user_codes",
    ),
)


def ranked_from(user_ids: np.ndarray, items: np.ndarray, scores: np.ndarray, n_items: int) -> Ranked:
    return Ranked(
        user_ids=torch.from_numpy(user_ids.astype(np.int64)),
        item_ids=torch.from_numpy(items.astype(np.int64)),
        scores=torch.from_numpy(scores.astype(np.float32)),
        num_item_ids=int(n_items),
    )


def eval_ranked(ranked: Ranked, targets) -> dict[str, float]:
    metrics = calc_metrics(ranked, targets, METRIC_NAMES, show_progress=False)
    out: dict[str, float] = {}
    for name, per_k in metrics.items():
        for k, v in per_k.items():
            out[f"{name}@{k}"] = float(v)
    return out


def load_codebook_matrices(ckpt_path: Path) -> list[np.ndarray]:
    state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    sd = state["model_state_dict"]
    keys = sorted(
        [k for k in sd if k.startswith("codebooks.") and k.endswith(".codebook")],
        key=lambda k: int(k.split(".")[1]),
    )
    return [sd[k].numpy().astype(np.float32) for k in keys]


def compute_zq(codes: np.ndarray, codebooks: list[np.ndarray]) -> np.ndarray:
    zq = np.zeros((codes.shape[0], codebooks[0].shape[1]), dtype=np.float32)
    for level, cb in enumerate(codebooks):
        zq += cb[codes[:, level]]
    return zq


def load_mostpop_metrics() -> dict[str, dict[str, float]] | None:
    path = SAVED_DIR / "mostpop" / "metrics.json"
    if not path.exists():
        return None
    raw = json.loads(path.read_text(encoding="utf-8"))
    out: dict[str, dict[str, float]] = {}
    for split in ("val", "test"):
        out[split] = {}
        for metric, per_k in raw[split].items():
            for k, value in per_k.items():
                out[split][f"{metric}@{int(k)}"] = float(value)
    return out


def add_row(
    rows: list[dict],
    tokenizer: str,
    method: str,
    seed: int,
    split: str,
    metrics: dict[str, float],
    extra: dict,
) -> None:
    rows.append(
        {
            "tokenizer": tokenizer,
            "method": method,
            "seed": seed,
            "split": split,
            **extra,
            **metrics,
        }
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    ap.add_argument("--source-run", default="sasrec_content_seed42_mean")
    ap.add_argument("--split-set", default="full")
    ap.add_argument("--knn-k", type=int, default=50)
    args = ap.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    item_map = load_item_id_map()
    n_items = item_map.n_items

    train_seqs = load_user_sequences([resolve_split_parquet(args.split_set, "train")], item_map)
    train_uids = np.asarray(sorted(train_seqs.keys()), dtype=np.int64)
    train_uid_to_idx = {int(uid): i for i, uid in enumerate(train_uids)}
    user_item = build_user_item_matrix(train_seqs, train_uids, n_items)

    pop = load_popularity(ITEM_EMBEDDINGS_PARQUET, item_map).cpu().numpy().astype(np.int64)
    fallback_items, fallback_scores = top_k_with_tiebreak(pop, k=100)

    eval_data: dict[str, dict[str, object]] = {}
    for split in ("val", "test"):
        uids = load_user_ids(args.split_set, split).cpu().numpy().astype(np.int64)
        eval_data[split] = {
            "uids": uids,
            "targets": build_targets(args.split_set, split, item_map, device="cpu"),
        }

    src_dir = USER_VECTORS_DIR / args.source_run
    z_train = np.load(src_dir / "train_vecs.npy").astype(np.float32)
    z_train_ids = np.load(src_dir / "train_user_ids.npy").astype(np.int64)
    assert np.array_equal(z_train_ids, train_uids)

    rows: list[dict] = []

    mostpop = load_mostpop_metrics()
    if mostpop is not None:
        for split in ("val", "test"):
            add_row(
                rows,
                tokenizer="baseline",
                method="popularity",
                seed=-1,
                split=split,
                metrics=mostpop[split],
                extra={"empty_group_fraction": 0.0, "mean_match_level": float("nan")},
            )

    for split in ("val", "test"):
        uids = eval_data[split]["uids"]
        z_query = np.load(src_dir / f"{split}_vecs.npy").astype(np.float32)
        z_query_ids = np.load(src_dir / f"{split}_user_ids.npy").astype(np.int64)
        assert np.array_equal(z_query_ids, uids)
        neigh = knn_neighbors(
            query_vecs=z_query,
            train_vecs=z_train,
            k=args.knn_k,
            query_user_ids=uids,
            train_user_ids=train_uids,
            exclude_self=True,
        )
        items, scores, n_fb = rank_by_groups(
            query_user_ids=uids,
            groups=[neigh[i] for i in range(neigh.shape[0])],
            user_item_matrix=user_item,
            k=100,
            fallback_top_k=(fallback_items, fallback_scores),
        )
        ranked = ranked_from(uids, items, scores, n_items)
        add_row(
            rows,
            tokenizer="baseline",
            method="knn_on_z",
            seed=-1,
            split=split,
            metrics=eval_ranked(ranked, eval_data[split]["targets"]),
            extra={"empty_group_fraction": n_fb / len(uids), "mean_match_level": float("nan")},
        )

    for candidate in CANDIDATES:
        for seed in args.seeds:
            run_name = candidate.run_name(seed)
            run_dir = candidate.saved_dir / run_name
            code_dir = candidate.codes_dir / run_name
            codebooks = load_codebook_matrices(run_dir / "model_best.pth")

            train_codes = np.load(code_dir / "train_codes.npy").astype(np.int64)
            train_code_ids = np.load(code_dir / "train_user_ids.npy").astype(np.int64)
            assert np.array_equal(train_code_ids, train_uids), f"{run_name}: train ids mismatch"
            train_zq = compute_zq(train_codes, codebooks)

            prefix_groups = build_prefix_groups(train_codes, train_uids)
            rng = np.random.default_rng(seed)
            perm_train_codes = train_codes[rng.permutation(train_codes.shape[0])]
            perm_prefix_groups = build_prefix_groups(perm_train_codes, train_uids)

            for split in ("val", "test"):
                uids = eval_data[split]["uids"]
                split_codes = np.load(code_dir / f"{split}_codes.npy").astype(np.int64)
                split_ids = np.load(code_dir / f"{split}_user_ids.npy").astype(np.int64)
                assert np.array_equal(split_ids, uids), f"{run_name}: {split} ids mismatch"

                for method, groups_source in (
                    ("prefix_match", prefix_groups),
                    ("prefix_match_permuted", perm_prefix_groups),
                ):
                    groups, levels = longest_prefix_match(
                        query_codes=split_codes,
                        query_user_ids=uids,
                        prefix_groups=groups_source,
                        train_uid_to_idx=train_uid_to_idx,
                        min_group_size=1,
                    )
                    items, scores, n_fb = rank_by_groups(
                        query_user_ids=uids,
                        groups=groups,
                        user_item_matrix=user_item,
                        k=100,
                        fallback_top_k=(fallback_items, fallback_scores),
                    )
                    ranked = ranked_from(uids, items, scores, n_items)
                    add_row(
                        rows,
                        tokenizer=candidate.tokenizer,
                        method=method,
                        seed=seed,
                        split=split,
                        metrics=eval_ranked(ranked, eval_data[split]["targets"]),
                        extra={
                            "empty_group_fraction": n_fb / len(uids),
                            "mean_match_level": float(levels[levels > 0].mean()) if np.any(levels > 0) else float("nan"),
                            "pct_level_1": float(np.mean(levels == 1)),
                            "pct_level_2": float(np.mean(levels == 2)),
                            "pct_level_3": float(np.mean(levels == 3)),
                            "pct_level_4": float(np.mean(levels == 4)),
                        },
                    )

                split_zq = compute_zq(split_codes, codebooks)
                neigh = knn_neighbors(
                    query_vecs=split_zq,
                    train_vecs=train_zq,
                    k=args.knn_k,
                    query_user_ids=uids,
                    train_user_ids=train_uids,
                    exclude_self=True,
                )
                items, scores, n_fb = rank_by_groups(
                    query_user_ids=uids,
                    groups=[neigh[i] for i in range(neigh.shape[0])],
                    user_item_matrix=user_item,
                    k=100,
                    fallback_top_k=(fallback_items, fallback_scores),
                )
                ranked = ranked_from(uids, items, scores, n_items)
                add_row(
                    rows,
                    tokenizer=candidate.tokenizer,
                    method="codebook_knn",
                    seed=seed,
                    split=split,
                    metrics=eval_ranked(ranked, eval_data[split]["targets"]),
                    extra={"empty_group_fraction": n_fb / len(uids), "mean_match_level": float("nan")},
                )
                logger.info(
                    "%s seed=%s split=%s prefix=%.4f perm=%.4f cb_knn=%.4f",
                    candidate.tokenizer,
                    seed,
                    split,
                    rows[-3]["recall@10"],
                    rows[-2]["recall@10"],
                    rows[-1]["recall@10"],
                )
                gc.collect()

    df = pl.DataFrame(rows)
    df.write_csv(OUT_CSV)

    metric_cols = [c for c in df.columns if c.endswith(("@10", "@100"))]
    summary = (
        df.group_by(["tokenizer", "method", "split"])
        .agg(
            [pl.col(c).mean().alias(f"{c}_mean") for c in metric_cols]
            + [pl.col(c).std(ddof=1).alias(f"{c}_std") for c in metric_cols]
            + [
                pl.col("empty_group_fraction").mean().alias("empty_group_fraction_mean"),
                pl.col("mean_match_level").mean().alias("mean_match_level_mean"),
                pl.len().alias("n"),
            ]
        )
        .sort(["split", "tokenizer", "method"])
    )
    summary.write_csv(OUT_SUMMARY)

    lines = ["# D4 K256 retrieval readiness", ""]
    for split in ("val", "test"):
        lines.append(f"## {split}")
        lines.append("")
        lines.append("| tokenizer | method | recall@10 | ndcg@10 | hitrate@10 | empty frac |")
        lines.append("|---|---|---:|---:|---:|---:|")
        sub = summary.filter(pl.col("split") == split)
        for r in sub.iter_rows(named=True):
            lines.append(
                f"| {r['tokenizer']} | {r['method']} | "
                f"{r['recall@10_mean']:.4f} | {r['ndcg@10_mean']:.4f} | "
                f"{r['hitrate@10_mean']:.4f} | {r['empty_group_fraction_mean']:.4f} |"
            )
        lines.append("")
    OUT_MD.write_text("\n".join(lines), encoding="utf-8")

    print(f"wrote {OUT_CSV}")
    print(f"wrote {OUT_SUMMARY}")
    print(f"wrote {OUT_MD}")


if __name__ == "__main__":
    main()
