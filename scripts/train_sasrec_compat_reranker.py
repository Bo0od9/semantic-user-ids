"""Train the SASRec-score CatBoost reranker."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from src.catboost_ranker import (  # noqa: E402
    CATEGORICAL_FEATURES,
    CatBoostTrainerConfig,
    InteractionConfig,
    InteractionFeatureBuilder,
    PRESETS,
    build_item_features,
    build_user_features,
    evaluate_catboost_ranker,
    load_user_codes_for_all,
    train_catboost_ranker,
)
from src.catboost_ranker.dataset import (  # noqa: E402
    assemble_feature_matrix,
    build_training_frame,
)
from src.catboost_ranker.eval_loop import save_per_user  # noqa: E402
from src.data import (  # noqa: E402
    ITEM_EMBEDDINGS_PARQUET,
    REPO_ROOT as _REPO_ROOT,
    build_targets,
    load_item_id_map,
    load_user_ids,
    resolve_split_parquet,
)
from src.metrics.metrics import calc_metrics, per_user_primary  # noqa: E402
from src.metrics.ranking import Ranked, Targets  # noqa: E402
from src.retrieval.sasrec_scorer import (  # noqa: E402
    load_sasrec_artifacts,
    score_full_catalog,
)
from src.utils.io import save_metrics  # noqa: E402
from src.utils.manifest import record_run  # noqa: E402
from src.utils.seed import set_seed  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


VARIANTS = (
    "sasrec_only_order",
    "sasrec_score_only_catboost",
    "sasrec_score_plus_stats",
    "sasrec_compat_real",
    "sasrec_compat_permuted_user",
    "sasrec_compat_permuted_item",
    "sasrec_compat_random_hash_user",
    "sasrec_compat_random_hash_item",
    "stats_only",
)
VARIANT_PRESETS: dict[str, str] = {
    "sasrec_score_only_catboost": "sasrec_only",
    "sasrec_score_plus_stats": "sasrec_only",
    "sasrec_compat_real": "sasrec_strong",
    "sasrec_compat_permuted_user": "sasrec_strong",
    "sasrec_compat_permuted_item": "sasrec_strong",
    "sasrec_compat_random_hash_user": "sasrec_strong",
    "sasrec_compat_random_hash_item": "sasrec_strong",
    "stats_only": "stats_only",
}
VARIANT_COMPAT_CONTROL_FLAG: dict[str, str] = {
    "sasrec_compat_real": "compat_real",
    "sasrec_compat_permuted_user": "compat_permuted_user",
    "sasrec_compat_permuted_item": "compat_permuted_item",
    "sasrec_compat_random_hash_user": "compat_random_hash_user",
    "sasrec_compat_random_hash_item": "compat_random_hash_item",
}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--variant",
        type=str,
        choices=VARIANTS,
        required=True,
        help="One of nine variants. See module docstring.",
    )
    p.add_argument(
        "--top-M",
        type=int,
        default=1000,
        choices=[100, 500, 1000, 5000],
        help="SASRec top-M candidate set size per test user. Default: 1000.",
    )
    p.add_argument(
        "--sasrec-id-run",
        type=str,
        default=None,
        help=(
            "SASRec-ID artefact run name under artifacts/user_vectors/<run>/. "
            "Default: sasrec_id_seed{seed}."
        ),
    )
    p.add_argument(
        "--cohort",
        type=str,
        choices=["1500_diagnostic", "full_test"],
        default="1500_diagnostic",
        help=(
            "Eval cohort. 1500_diagnostic = paired Wilcoxon vs Sprint 2 baseline. "
            "full_test = all 8428 test users (practical only for "
            "sasrec_only_order). Default: 1500_diagnostic."
        ),
    )
    p.add_argument("--eval-subsample-seed", type=int, default=42)
    p.add_argument("--split-set", type=str, default="full")
    p.add_argument(
        "--user-codes-run",
        type=str,
        default=None,
        help="HSK user codes run (default: hskmeans_B16-8-8_m5_seed{seed}).",
    )
    p.add_argument(
        "--user-codes-dir",
        type=str,
        default=None,
        help="User codes root (default: research/hskmeans/artifacts/user_codes).",
    )
    p.add_argument(
        "--compat-run",
        type=str,
        default=None,
        help="Compatibility tables run (default: hsk_user_x_hsk_item_seed{seed}).",
    )
    p.add_argument(
        "--use-a2-listens",
        action="store_true",
        help=(
            "Use train ∪ val for per-user listens (A2 protocol). Requires "
            "compat_run built with --source-splits train val."
        ),
    )
    p.add_argument("--n-positives-train", type=int, default=500_000)
    p.add_argument("--n-positives-val", type=int, default=50_000)
    p.add_argument("--n-negatives", type=int, default=1)
    p.add_argument("--iterations", type=int, default=120)
    p.add_argument("--depth", type=int, default=6)
    p.add_argument("--learning-rate", type=float, default=0.1)
    p.add_argument("--l2-leaf-reg", type=float, default=3.0)
    p.add_argument("--od-wait", type=int, default=20)
    p.add_argument(
        "--K-for-ranking",
        type=int,
        default=100,
        help="Top-K saved in per_user files. Default: 100 (k=10/k=100 metrics).",
    )
    p.add_argument(
        "--eval-batch-size",
        type=int,
        default=100,
        help="User batch size for rerank scoring.",
    )
    p.add_argument("--out-dir", type=Path, default=None)
    p.add_argument(
        "--sasrec-score-state-source",
        type=str,
        choices=["split_aware", "legacy_first_available"],
        default="split_aware",
        help=(
            "How to pick the SASRec user state for the ``sasrec_score`` feature. "
            "``split_aware`` (default) routes train/val/test CatBoost rows to "
            "their own SASRec state cutoff (Part-7 fix). "
            "``legacy_first_available`` reproduces the pre-fix collapse "
            "(test→val→train, first wins) used by Block D D1 archive runs."
        ),
    )
    return p.parse_args(argv)


def _run_name(
    variant: str,
    top_M: int,
    seed: int,
    run_tag: str = "",
    sasrec_score_state_source: str = "split_aware",
) -> str:
    tag = f"__{run_tag}" if run_tag else ""
    state_tag = (
        "__splitaware" if sasrec_score_state_source == "split_aware" else ""
    )
    return (
        f"sasrec_compat_reranker__variant_{variant}__M{top_M}{tag}{state_tag}"
        f"_seed{seed}"
    )


def _select_eval_uids(
    cohort: str,
    test_uids: np.ndarray,
    eval_subsample_seed: int,
) -> np.ndarray:
    if cohort == "full_test":
        return np.sort(test_uids.astype(np.int64))
    if cohort == "1500_diagnostic":
        if test_uids.shape[0] <= 1500:
            return np.sort(test_uids.astype(np.int64))
        rng = np.random.default_rng(int(eval_subsample_seed))
        idx = rng.choice(test_uids.shape[0], size=1500, replace=False)
        return np.sort(test_uids[idx].astype(np.int64))
    raise ValueError(f"Unknown cohort {cohort!r}")


def _generate_topM_candidates(
    sasrec_id_run: str,
    eval_uids: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute SASRec top-M candidates for ``eval_uids``."""
    run_dir = REPO_ROOT / "artifacts" / "user_vectors" / sasrec_id_run
    z_test, item_matrix, test_uids_in_run = load_sasrec_artifacts(run_dir, "test")
    test_uid_to_row = {int(u): i for i, u in enumerate(test_uids_in_run.tolist())}
    rows = np.asarray(
        [test_uid_to_row[int(u)] for u in eval_uids.tolist()],
        dtype=np.int64,
    )
    z_eval = z_test[rows]
    return z_eval, item_matrix, rows, test_uids_in_run


def _per_user_at_k_from_topK(
    user_ids: np.ndarray,
    topk_items: np.ndarray,
    topk_scores: np.ndarray,
    targets: Targets,
    k: int,
    n_items: int,
) -> dict[str, torch.Tensor]:
    """Build per_user_primary output for a SASRec top-K emission (no CatBoost)."""
    order = np.argsort(user_ids, kind="stable")
    user_ids_sorted = user_ids[order]
    items_sorted = topk_items[order]
    scores_sorted = topk_scores[order]
    ranked = Ranked(
        user_ids=torch.from_numpy(user_ids_sorted.astype(np.int64)),
        item_ids=torch.from_numpy(items_sorted.astype(np.int64)),
        scores=torch.from_numpy(scores_sorted.astype(np.float32)),
        num_item_ids=int(n_items),
    )
    eval_users_set = set(user_ids_sorted.tolist())
    keep_mask = torch.tensor(
        [int(u) in eval_users_set for u in targets.user_ids.cpu().numpy().tolist()],
        dtype=torch.bool,
    )
    if not bool(keep_mask.all().item()):
        targets = Targets(
            user_ids=targets.user_ids[keep_mask],
            item_ids=[t for t, kk in zip(targets.item_ids, keep_mask.tolist(), strict=True) if kk],
        )
    return per_user_primary(ranked, targets, k=k), ranked, targets


def _candidate_recall(
    candidates: np.ndarray,
    targets: Targets,
    eval_uids: np.ndarray,
) -> float:
    """Fraction of eval users whose target is in their top-M candidate set."""
    target_uids = targets.user_ids.cpu().numpy().astype(np.int64)
    target_items = targets.item_ids
    uid_to_target_set: dict[int, set[int]] = {}
    for uid, items in zip(target_uids.tolist(), target_items, strict=True):
        uid_to_target_set[int(uid)] = set(int(x) for x in items.cpu().numpy().tolist())
    hits = 0
    total = 0
    for i, uid in enumerate(eval_uids.tolist()):
        if int(uid) not in uid_to_target_set:
            continue
        cand_set = set(int(x) for x in candidates[i].tolist())
        targets_for_user = uid_to_target_set[int(uid)]
        if cand_set & targets_for_user:
            hits += 1
        total += 1
    if total == 0:
        return 0.0
    return float(hits) / float(total)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    seed = int(args.seed)
    variant = str(args.variant)
    top_M = int(args.top_M)

    set_seed(seed, cudnn_deterministic=True)

    sasrec_id_run = args.sasrec_id_run or f"sasrec_id_seed{seed}"
    run_tag_parts: list[str] = []
    if args.use_a2_listens:
        run_tag_parts.append("a2")
    if args.cohort == "full_test":
        run_tag_parts.append("full")
    run_tag = "_".join(run_tag_parts)
    run_name = _run_name(
        variant,
        top_M,
        seed,
        run_tag=run_tag,
        sasrec_score_state_source=str(args.sasrec_score_state_source),
    )
    out_dir = args.out_dir or (_REPO_ROOT / "saved" / run_name)
    out_dir.mkdir(parents=True, exist_ok=True)

    effective_args_path = out_dir / "effective_args.json"
    with effective_args_path.open("w") as fh:
        json.dump({k: str(v) for k, v in sorted(vars(args).items())}, fh, indent=2)

    logger.info(
        "Block D D1 SASRec reranker | run=%s seed=%d variant=%s M=%d cohort=%s use_a2=%s",
        run_name, seed, variant, top_M, args.cohort, args.use_a2_listens,
    )

    train_parquet = resolve_split_parquet(args.split_set, "train")
    val_parquet = resolve_split_parquet(args.split_set, "val")
    item_id_map = load_item_id_map()

    train_uids = load_user_ids(args.split_set, "train").cpu().numpy().astype(np.int64)
    val_uids = load_user_ids(args.split_set, "val").cpu().numpy().astype(np.int64)
    test_uids = load_user_ids(args.split_set, "test").cpu().numpy().astype(np.int64)
    all_uids = np.array(
        sorted(set(train_uids.tolist()) | set(val_uids.tolist()) | set(test_uids.tolist())),
        dtype=np.int64,
    )
    eval_uids = _select_eval_uids(args.cohort, test_uids, args.eval_subsample_seed)
    logger.info("eval cohort: %s, n_eval_users=%d", args.cohort, eval_uids.shape[0])

    logger.info("Loading SASRec-ID artefacts: %s", sasrec_id_run)
    z_eval, item_matrix_sasrec, _, _ = _generate_topM_candidates(
        sasrec_id_run=sasrec_id_run, eval_uids=eval_uids,
    )
    logger.info(
        "SASRec full-catalog top-%d for %d users (item_matrix=%s)",
        top_M, eval_uids.shape[0], item_matrix_sasrec.shape,
    )
    candidates, sasrec_scores = score_full_catalog(
        z_users=z_eval,
        item_matrix=item_matrix_sasrec,
        top_k=int(top_M),
        batch_size=int(args.eval_batch_size),
    )
    np.save(out_dir / "candidates.npy", candidates)

    device = torch.device("cpu")
    targets = build_targets(args.split_set, "test", item_id_map, device=device)
    cand_recall_M = _candidate_recall(candidates, targets, eval_uids)
    logger.info("candidate_recall@%d = %.4f", top_M, cand_recall_M)

    input_artifacts = [train_parquet, val_parquet]

    if variant == "sasrec_only_order":
        with record_run(
            experiment_id="sasrec_compat_reranker",
            seed=seed,
            config_path=str(effective_args_path.relative_to(_REPO_ROOT)),
            output_paths=[out_dir / "metrics.json", out_dir / "candidates.npy"],
            input_artifacts=input_artifacts,
            notes=f"variant={variant},M={top_M},cohort={args.cohort}",
        ) as run:
            K_eval = min(int(args.K_for_ranking), int(top_M))
            topK_items = candidates[:, :K_eval]
            topK_scores = sasrec_scores[:, :K_eval]
            metrics_list = [
                "recall@10", "recall@100", "ndcg@10", "ndcg@100",
                "hitrate@10", "hitrate@100", "coverage@10", "coverage@100",
            ]
            order = np.argsort(eval_uids, kind="stable")
            ranked = Ranked(
                user_ids=torch.from_numpy(eval_uids[order].astype(np.int64)),
                item_ids=torch.from_numpy(topK_items[order].astype(np.int64)),
                scores=torch.from_numpy(topK_scores[order].astype(np.float32)),
                num_item_ids=item_id_map.n_items,
            )
            eval_users_set = set(eval_uids.tolist())
            keep_mask = torch.tensor(
                [int(u) in eval_users_set for u in targets.user_ids.cpu().numpy().tolist()],
                dtype=torch.bool,
            )
            targets_eval = (
                Targets(
                    user_ids=targets.user_ids[keep_mask],
                    item_ids=[t for t, kk in zip(targets.item_ids, keep_mask.tolist(), strict=True) if kk],
                )
                if not bool(keep_mask.all().item())
                else targets
            )
            metrics = calc_metrics(ranked, targets_eval, metrics_list, show_progress=False)
            metrics["candidate_recall"] = {top_M: cand_recall_M}

            save_metrics(
                out_dir / "metrics.json",
                {
                    "run_name": run_name,
                    "experiment": "block_d_d1_sasrec_compat_reranker",
                    "variant": variant,
                    "top_M": top_M,
                    "cohort": args.cohort,
                    "use_a2_listens": bool(args.use_a2_listens),
                    "feature_preset": None,
                    "active_interaction_features": [],
                    "sasrec_score_state_source": str(
                        args.sasrec_score_state_source
                    ),
                    "n_eval_users": int(eval_uids.shape[0]),
                    "metrics": metrics,
                },
            )
            save_per_user(out_dir / "per_user_at10.npz", ranked=ranked, targets=targets_eval, k=10)
            save_per_user(out_dir / "per_user_at100.npz", ranked=ranked, targets=targets_eval, k=100)
            run.set_n_users(int(eval_uids.shape[0]))
            logger.info("Done (sasrec_only_order) → %s", out_dir.relative_to(_REPO_ROOT))
        return 0

    rqvae_run = f"rqvae_D4_K256_seed{seed}"
    hsk_run = args.user_codes_run or f"hskmeans_B16-8-8_m5_seed{seed}"
    compat_run = args.compat_run or f"hsk_user_x_hsk_item_seed{seed}"
    user_codes_root = (
        Path(args.user_codes_dir).resolve()
        if args.user_codes_dir
        else _REPO_ROOT / "research" / "hskmeans" / "artifacts" / "user_codes"
    )
    input_artifacts.extend([
        _REPO_ROOT / "artifacts" / "user_codes" / rqvae_run,
        _REPO_ROOT / "artifacts" / "compatibility" / compat_run,
        user_codes_root / hsk_run,
        _REPO_ROOT / "artifacts" / "user_vectors" / sasrec_id_run,
    ])
    input_artifacts = [p for p in input_artifacts if p.exists()]
    output_paths = [
        out_dir / "metrics.json",
        out_dir / "model.cbm",
        out_dir / "per_user_at10.npz",
        out_dir / "per_user_at100.npz",
        out_dir / "candidates.npy",
    ]

    with record_run(
        experiment_id="sasrec_compat_reranker",
        seed=seed,
        config_path=str(effective_args_path.relative_to(_REPO_ROOT)),
        output_paths=output_paths,
        input_artifacts=input_artifacts,
        notes=(
            f"variant={variant},M={top_M},cohort={args.cohort},"
            f"use_a2_listens={args.use_a2_listens}"
        ),
    ) as run:
        return _train_and_eval_catboost(
            args=args, seed=seed, variant=variant, top_M=top_M,
            sasrec_id_run=sasrec_id_run,
            run_name=run_name, out_dir=out_dir,
            train_parquet=train_parquet, val_parquet=val_parquet,
            item_id_map=item_id_map, all_uids=all_uids,
            eval_uids=eval_uids, candidates=candidates,
            cand_recall_M=cand_recall_M, targets=targets, run=run,
            rqvae_run=rqvae_run, hsk_run=hsk_run, compat_run=compat_run,
            user_codes_root=user_codes_root,
        )


def _train_and_eval_catboost(
    *,
    args, seed, variant, top_M, sasrec_id_run,
    run_name, out_dir, train_parquet, val_parquet,
    item_id_map, all_uids, eval_uids, candidates, cand_recall_M, targets, run,
    rqvae_run, hsk_run, compat_run, user_codes_root,
) -> int:
    logger.info("Computing item features (no audio)")
    item_feats = build_item_features(
        train_parquet=train_parquet,
        item_embeddings_parquet=ITEM_EMBEDDINGS_PARQUET,
        item_id_map=item_id_map,
        include_audio=False,
    )
    user_feats = build_user_features(train_parquet=train_parquet, uids=all_uids)
    uid_to_row = {int(uid): i for i, uid in enumerate(all_uids.tolist())}

    preset = VARIANT_PRESETS[variant]
    active_features = PRESETS[preset]
    interaction_builder: InteractionFeatureBuilder | None = None

    if active_features:
        compat_control = VARIANT_COMPAT_CONTROL_FLAG.get(variant, "compat_real")
        ic = InteractionConfig(
            seed=seed,
            sasrec_content_run=f"sasrec_content_seed{seed}_mean",
            audio_centroid_run="audio_centroid",
            rqvae_run=rqvae_run,
            codemf_run=f"codemf_3_7_seed{seed}",
            hskmeans_run=hsk_run,
            compat_run=compat_run,
            compat_permute_user=(compat_control == "compat_permuted_user"),
            compat_permute_item=(compat_control == "compat_permuted_item"),
            compat_random_hash_user=(compat_control == "compat_random_hash_user"),
            compat_random_hash_item=(compat_control == "compat_random_hash_item"),
            sasrec_id_run=sasrec_id_run,
            use_a2_listens=bool(args.use_a2_listens),
            sasrec_score_state_source=str(args.sasrec_score_state_source),
        )
        rqvae_codes = load_user_codes_for_all(
            _REPO_ROOT / "artifacts" / "user_codes" / ic.rqvae_run,
            all_uids,
        )
        hsk_codes = load_user_codes_for_all(
            user_codes_root / ic.hskmeans_run,
            all_uids,
        )
        interaction_builder = InteractionFeatureBuilder(
            cfg=ic,
            active_features=active_features,
            all_uids=all_uids,
            user_codes_rqvae=rqvae_codes,
            user_codes_hsk=hsk_codes,
            item_id_map=item_id_map,
            train_parquet=train_parquet,
            permute_seed=seed,
            val_parquet=val_parquet,
        )
        logger.info(
            "Interaction builder | preset=%s features=%s compat_variant=%s",
            preset, list(active_features), ic.compat_variant_tag,
        )
    else:
        logger.info("No interaction features (preset=stats_only)")

    u_tr, i_tr, y_tr = build_training_frame(
        train_parquet=train_parquet,
        item_id_map=item_id_map,
        n_positives=int(args.n_positives_train),
        n_negatives=int(args.n_negatives),
        seed=seed,
    )
    u_va, i_va, y_va = build_training_frame(
        train_parquet=val_parquet,
        item_id_map=item_id_map,
        n_positives=int(args.n_positives_val),
        n_negatives=int(args.n_negatives),
        seed=seed + 1,
    )

    def _assemble(u_arr: np.ndarray, i_arr: np.ndarray, *, split: str):
        x_inter = None
        x_names = None
        if interaction_builder is not None:
            u_idx = np.asarray([uid_to_row[int(u)] for u in u_arr], dtype=np.int64)
            x_inter = interaction_builder.compute_for_pairs(
                u_idx, i_arr, split=split,
            )
            x_names = interaction_builder.feature_names
        return assemble_feature_matrix(
            user_rows=u_arr,
            item_ids_dense=i_arr,
            user_feat_matrix=user_feats.matrix,
            item_feat_matrix=item_feats.matrix,
            user_codes_matrix=None,
            uid_to_row=uid_to_row,
            interaction_features=x_inter,
            interaction_feature_names=x_names,
        )

    X_tr = _assemble(u_tr, i_tr, split="train")
    X_va = _assemble(u_va, i_va, split="val")
    logger.info("X_tr shape=%s X_va shape=%s", X_tr.shape, X_va.shape)

    cat_feature_idx: list[int] = []
    cat_col_names = [f"x_{f}" for f in active_features if f in CATEGORICAL_FEATURES]
    if cat_col_names:
        cat_feature_idx = [list(X_tr.columns).index(c) for c in cat_col_names]
        for c in cat_col_names:
            X_tr[c] = X_tr[c].astype(np.int64)
            X_va[c] = X_va[c].astype(np.int64)

    tcfg = CatBoostTrainerConfig(
        iterations=int(args.iterations),
        depth=int(args.depth),
        learning_rate=float(args.learning_rate),
        l2_leaf_reg=float(args.l2_leaf_reg),
        loss_function="Logloss",
        eval_metric="Logloss",
        od_type="Iter",
        od_wait=int(args.od_wait),
        random_seed=seed,
        verbose=30,
        thread_count=-1,
    )
    model = train_catboost_ranker(
        X_train=X_tr, y_train=y_tr, X_val=X_va, y_val=y_va,
        cat_feature_indices=cat_feature_idx, cfg=tcfg, out_dir=out_dir,
    )
    logger.info("Training done. best_iteration=%s", model.get_best_iteration())

    metrics_list = [
        "recall@10", "recall@100", "ndcg@10", "ndcg@100",
        "hitrate@10", "hitrate@100", "coverage@10", "coverage@100",
    ]
    metrics, ranked, targets_eval = evaluate_catboost_ranker(
        model=model,
        item_feat_matrix=item_feats.matrix,
        user_feat_matrix=user_feats.matrix,
        user_codes_matrix=None,
        uid_to_row=uid_to_row,
        test_uids=eval_uids,
        item_id_map=item_id_map,
        train_parquet_split_set=args.split_set,
        metrics_list=metrics_list,
        batch_size=int(args.eval_batch_size),
        K_for_ranking=int(args.K_for_ranking),
        interaction_builder=interaction_builder,
        candidates_per_user=candidates,
        split="test",
    )
    metrics["candidate_recall"] = {top_M: cand_recall_M}
    logger.info("metrics: %s", metrics)

    save_metrics(
        out_dir / "metrics.json",
        {
            "run_name": run_name,
            "experiment": "block_d_d1_sasrec_compat_reranker",
            "variant": variant,
            "top_M": top_M,
            "cohort": args.cohort,
            "use_a2_listens": bool(args.use_a2_listens),
            "feature_preset": preset,
            "active_interaction_features": list(active_features),
            "compat_variant_tag": (
                interaction_builder.cfg.compat_variant_tag
                if interaction_builder is not None
                else "none"
            ),
            "sasrec_score_state_source": str(args.sasrec_score_state_source),
            "n_features_total": int(X_tr.shape[1]),
            "best_iteration": int(model.get_best_iteration()),
            "n_eval_users": int(eval_uids.shape[0]),
            "metrics": metrics,
        },
    )
    save_per_user(out_dir / "per_user_at10.npz", ranked=ranked, targets=targets_eval, k=10)
    save_per_user(out_dir / "per_user_at100.npz", ranked=ranked, targets=targets_eval, k=100)
    run.set_n_users(int(eval_uids.shape[0]))
    logger.info("Done → %s", out_dir.relative_to(_REPO_ROOT))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
