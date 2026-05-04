"""Train the hard-negative listwise CatBoost reranker."""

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
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from src.catboost_ranker import (  # noqa: E402
    CATEGORICAL_FEATURES,
    InteractionConfig,
    InteractionFeatureBuilder,
    ListwiseCatBoostConfig,
    PRESETS,
    build_item_features,
    build_listwise_training_frame,
    build_user_features,
    evaluate_listwise_rerank,
    load_user_codes_for_all,
    train_listwise_ranker,
)
from src.catboost_ranker.dataset import assemble_feature_matrix  # noqa: E402
from src.catboost_ranker.eval_loop import save_per_user  # noqa: E402
from src.catboost_ranker.sasrec_scores import SasrecScoreProvider  # noqa: E402
from src.data import (  # noqa: E402
    ITEM_EMBEDDINGS_PARQUET,
    REPO_ROOT as _REPO_ROOT,
    build_targets,
    load_item_id_map,
    load_user_ids,
    resolve_split_parquet,
)
from src.metrics.metrics import calc_metrics  # noqa: E402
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


PRESET_CONFIG: dict[str, dict[str, str | None]] = {
    "sasrec_only": {
        "preset_name": "sasrec_only",
        "compat_control": "compat_real",
    },
    "sasrec_stats": {
        "preset_name": "stats_only",
        "compat_control": None,
    },
    "sasrec_stats_semantic_real": {
        "preset_name": "sasrec_strong",
        "compat_control": "compat_real",
    },
    "sasrec_stats_semantic_permuted": {
        "preset_name": "sasrec_strong",
        "compat_control": "compat_permuted_user",
    },
}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--preset-id",
        type=str,
        choices=list(PRESET_CONFIG.keys()),
        default=None,
        help=(
            "Feature preset id (Optional 2 family of 4 variants). Required "
            "unless --baseline-only is set."
        ),
    )
    p.add_argument(
        "--loss-function",
        type=str,
        choices=["YetiRank", "PairLogit"],
        default="YetiRank",
        help="Listwise / pairwise CatBoost objective. Required for CatBoost variants.",
    )
    p.add_argument(
        "--baseline-only",
        action="store_true",
        help=(
            "Skip CatBoost training. Emit SASRec top-K directly as a "
            "no-rerank baseline (HN3 contrast)."
        ),
    )
    p.add_argument(
        "--top-M",
        type=int,
        default=1000,
        help="SASRec top-M candidate pool per user (both train and eval).",
    )
    p.add_argument(
        "--exclude-all-user-positives",
        action="store_true",
        help=(
            "Drop ALL known user positives (train+val+test) from the hard-"
            "negative pool, not just the row's own positive. Closes the "
            "false-negative contamination flagged in Стадия 4 of "
            "docs/fix_instruction.md (other clicked items rank high in "
            "SASRec top-M and would otherwise be labeled as negatives). "
            "Adds suffix '_excl_all_pos' to run_name."
        ),
    )
    p.add_argument(
        "--group-size",
        type=int,
        default=20,
        help="Total rows per group = 1 positive + (group_size-1) hard negatives.",
    )
    p.add_argument(
        "--cohort",
        type=str,
        choices=["1500_diagnostic", "full_test"],
        default="1500_diagnostic",
    )
    p.add_argument("--eval-subsample-seed", type=int, default=42)
    p.add_argument("--split-set", type=str, default="full")
    p.add_argument(
        "--sasrec-id-run",
        type=str,
        default=None,
        help="Defaults to sasrec_id_seed{seed}.",
    )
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
        help="Compat tables run (default: hsk_user_x_hsk_item_seed{seed}).",
    )
    p.add_argument("--n-positives-train", type=int, default=50_000)
    p.add_argument("--n-positives-val", type=int, default=10_000)
    p.add_argument("--iterations", type=int, default=120)
    p.add_argument("--depth", type=int, default=6)
    p.add_argument("--learning-rate", type=float, default=0.08)
    p.add_argument("--l2-leaf-reg", type=float, default=3.0)
    p.add_argument("--od-wait", type=int, default=30)
    p.add_argument("--K-for-ranking", type=int, default=100)
    p.add_argument(
        "--eval-batch-size",
        type=int,
        default=50,
        help="Users per rerank batch (smaller helps when M=1000 and many features).",
    )
    p.add_argument("--out-dir", type=Path, default=None)
    return p.parse_args(argv)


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


def _run_name(
    *,
    baseline_only: bool,
    loss_function: str,
    preset_id: str | None,
    seed: int,
    cohort: str,
    exclude_all_user_positives: bool = False,
) -> str:
    cohort_tag = "__full" if cohort == "full_test" else ""
    excl_tag = "_excl_all_pos" if exclude_all_user_positives else ""
    if baseline_only:
        return f"hardneg_baseline_sasrec_order{cohort_tag}_seed{seed}"
    return f"hardneg_{loss_function}_{preset_id}{excl_tag}{cohort_tag}_seed{seed}"


def _generate_topM_test_candidates(
    sasrec_id_run: str,
    eval_uids: np.ndarray,
    top_M: int,
    batch_size: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """SASRec test-state top-M for the eval cohort."""
    run_dir = REPO_ROOT / "artifacts" / "user_vectors" / sasrec_id_run
    z_test, item_matrix, test_uids_in_run = load_sasrec_artifacts(run_dir, "test")
    test_uid_to_row = {int(u): i for i, u in enumerate(test_uids_in_run.tolist())}
    rows = np.asarray(
        [test_uid_to_row[int(u)] for u in eval_uids.tolist()],
        dtype=np.int64,
    )
    z_eval = z_test[rows]
    candidates, scores = score_full_catalog(
        z_users=z_eval,
        item_matrix=item_matrix,
        top_k=int(top_M),
        batch_size=int(batch_size),
    )
    return candidates, scores, item_matrix


def _candidate_recall(
    candidates: np.ndarray,
    targets: Targets,
    eval_uids: np.ndarray,
) -> float:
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


def _emit_sasrec_baseline(
    *,
    out_dir: Path,
    run_name: str,
    eval_uids: np.ndarray,
    candidates: np.ndarray,
    sasrec_scores: np.ndarray,
    targets: Targets,
    cand_recall_M: float,
    top_M: int,
    item_id_map,
    cohort: str,
    K_for_ranking: int,
) -> None:
    """Write the no-rerank SASRec baseline metrics + per-user files."""
    K_eval = min(int(K_for_ranking), int(top_M))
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
            item_ids=[
                t for t, kk in zip(targets.item_ids, keep_mask.tolist(), strict=True) if kk
            ],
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
            "experiment": "hard_negative_catboost_reranker",
            "variant": "baseline_sasrec_order",
            "loss_function": None,
            "preset_id": None,
            "top_M": top_M,
            "cohort": cohort,
            "n_eval_users": int(eval_uids.shape[0]),
            "metrics": metrics,
        },
    )
    save_per_user(out_dir / "per_user_at10.npz", ranked=ranked, targets=targets_eval, k=10)
    save_per_user(out_dir / "per_user_at100.npz", ranked=ranked, targets=targets_eval, k=100)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    seed = int(args.seed)
    set_seed(seed, cudnn_deterministic=True)

    if not args.baseline_only and args.preset_id is None:
        raise SystemExit("--preset-id is required unless --baseline-only is set")

    sasrec_id_run = args.sasrec_id_run or f"sasrec_id_seed{seed}"
    if args.baseline_only and args.exclude_all_user_positives:
        logger.warning(
            "--exclude-all-user-positives ignored under --baseline-only "
            "(baseline emits SASRec top-K without training-frame negatives). "
            "run_name will NOT carry the _excl_all_pos suffix."
        )
    run_name = _run_name(
        baseline_only=bool(args.baseline_only),
        loss_function=str(args.loss_function),
        preset_id=str(args.preset_id) if args.preset_id else None,
        seed=seed,
        cohort=str(args.cohort),
        exclude_all_user_positives=bool(args.exclude_all_user_positives),
    )
    out_dir = args.out_dir or (_REPO_ROOT / "saved" / run_name)
    out_dir.mkdir(parents=True, exist_ok=True)

    effective_args_path = out_dir / "effective_args.json"
    with effective_args_path.open("w") as fh:
        json.dump({k: str(v) for k, v in sorted(vars(args).items())}, fh, indent=2)

    logger.info(
        "Hard-negative listwise reranker | run=%s seed=%d baseline_only=%s preset=%s loss=%s",
        run_name, seed, args.baseline_only, args.preset_id, args.loss_function,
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
    logger.info("eval cohort=%s n_eval_users=%d", args.cohort, eval_uids.shape[0])

    logger.info("Loading SASRec-ID artefacts: %s", sasrec_id_run)
    candidates_test, sasrec_test_scores, _ = _generate_topM_test_candidates(
        sasrec_id_run=sasrec_id_run,
        eval_uids=eval_uids,
        top_M=int(args.top_M),
        batch_size=int(args.eval_batch_size),
    )
    np.save(out_dir / "candidates.npy", candidates_test)

    device = torch.device("cpu")
    targets = build_targets(args.split_set, "test", item_id_map, device=device)
    cand_recall_M = _candidate_recall(candidates_test, targets, eval_uids)
    logger.info("candidate_recall@%d = %.4f", args.top_M, cand_recall_M)

    input_artifacts = [
        train_parquet,
        val_parquet,
        _REPO_ROOT / "artifacts" / "user_vectors" / sasrec_id_run,
    ]
    output_paths = [
        out_dir / "metrics.json",
        out_dir / "per_user_at10.npz",
        out_dir / "per_user_at100.npz",
        out_dir / "candidates.npy",
    ]

    if args.baseline_only:
        with record_run(
            experiment_id="hard_negative_catboost_reranker",
            seed=seed,
            config_path=str(effective_args_path.relative_to(_REPO_ROOT)),
            output_paths=output_paths,
            input_artifacts=[p for p in input_artifacts if p.exists()],
            notes=f"variant=baseline_sasrec_order,M={args.top_M},cohort={args.cohort}",
        ) as run:
            _emit_sasrec_baseline(
                out_dir=out_dir,
                run_name=run_name,
                eval_uids=eval_uids,
                candidates=candidates_test,
                sasrec_scores=sasrec_test_scores,
                targets=targets,
                cand_recall_M=cand_recall_M,
                top_M=int(args.top_M),
                item_id_map=item_id_map,
                cohort=args.cohort,
                K_for_ranking=int(args.K_for_ranking),
            )
            run.set_n_users(int(eval_uids.shape[0]))
            logger.info("Done (baseline_sasrec_order) → %s", out_dir.relative_to(_REPO_ROOT))
        return 0

    preset_id = str(args.preset_id)
    preset_cfg = PRESET_CONFIG[preset_id]
    preset_name = str(preset_cfg["preset_name"])
    compat_control = preset_cfg["compat_control"]
    active_features = PRESETS[preset_name]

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
    ])
    input_artifacts = [p for p in input_artifacts if p.exists()]
    output_paths.append(out_dir / "model.cbm")

    logger.info(
        "preset_id=%s preset_name=%s compat_control=%s active=%s",
        preset_id, preset_name, compat_control, list(active_features),
    )

    with record_run(
        experiment_id="hard_negative_catboost_reranker",
        seed=seed,
        config_path=str(effective_args_path.relative_to(_REPO_ROOT)),
        output_paths=output_paths,
        input_artifacts=input_artifacts,
        notes=(
            f"variant={preset_id},loss={args.loss_function},M={args.top_M},"
            f"cohort={args.cohort},compat_control={compat_control},"
            f"excl_all_pos={bool(args.exclude_all_user_positives)}"
        ),
    ) as run:
        logger.info("Computing item features (no audio)")
        item_feats = build_item_features(
            train_parquet=train_parquet,
            item_embeddings_parquet=ITEM_EMBEDDINGS_PARQUET,
            item_id_map=item_id_map,
            include_audio=False,
        )
        user_feats = build_user_features(train_parquet=train_parquet, uids=all_uids)
        uid_to_row = {int(uid): i for i, uid in enumerate(all_uids.tolist())}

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
            sasrec_score_state_source="split_aware",
        )
        rqvae_codes = load_user_codes_for_all(
            _REPO_ROOT / "artifacts" / "user_codes" / ic.rqvae_run,
            all_uids,
        )
        hsk_codes = load_user_codes_for_all(
            user_codes_root / ic.hskmeans_run,
            all_uids,
        )
        interaction_builder: InteractionFeatureBuilder | None
        if active_features:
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
        else:
            interaction_builder = None
        logger.info(
            "InteractionBuilder | preset=%s active=%s",
            preset_name, list(active_features),
        )

        provider_for_mining: SasrecScoreProvider
        if (
            interaction_builder is not None
            and interaction_builder._sasrec_provider is not None  # noqa: SLF001
        ):
            provider_for_mining = interaction_builder._sasrec_provider  # noqa: SLF001
        else:
            provider_for_mining = SasrecScoreProvider(
                run_name=sasrec_id_run,
                all_uids=all_uids,
                item_id_map=item_id_map,
            )

        n_negatives = int(args.group_size) - 1
        excl_all = bool(args.exclude_all_user_positives)
        all_splits: tuple[Path, Path, Path] | None = (
            (
                train_parquet,
                val_parquet,
                resolve_split_parquet(args.split_set, "test"),
            )
            if excl_all
            else None
        )
        logger.info(
            "Building listwise train frame: n_pos=%d group_size=%d top_M=%d excl_all=%s",
            args.n_positives_train, args.group_size, args.top_M, excl_all,
        )
        uids_tr, items_tr, y_tr, group_tr = build_listwise_training_frame(
            split_parquet=train_parquet,
            item_id_map=item_id_map,
            sasrec_provider=provider_for_mining,
            uid_to_row=uid_to_row,
            split="train",
            n_positives=int(args.n_positives_train),
            n_negatives=n_negatives,
            top_m_hard_neg=int(args.top_M),
            seed=seed,
            exclude_all_user_positives=excl_all,
            all_split_parquets=all_splits,
        )
        logger.info("Building listwise val frame: n_pos=%d", args.n_positives_val)
        uids_va, items_va, y_va, group_va = build_listwise_training_frame(
            split_parquet=val_parquet,
            item_id_map=item_id_map,
            sasrec_provider=provider_for_mining,
            uid_to_row=uid_to_row,
            split="val",
            n_positives=int(args.n_positives_val),
            n_negatives=n_negatives,
            top_m_hard_neg=int(args.top_M),
            seed=seed + 1,
            exclude_all_user_positives=excl_all,
            all_split_parquets=all_splits,
        )
        logger.info(
            "Train rows=%d val rows=%d (group_size=%d)",
            uids_tr.shape[0], uids_va.shape[0], args.group_size,
        )

        def _assemble(
            u_arr: np.ndarray,
            i_arr: np.ndarray,
            *,
            split: str,
        ) -> pd.DataFrame:
            x_inter = None
            x_names = None
            if interaction_builder is not None:
                u_idx = np.asarray(
                    [uid_to_row[int(u)] for u in u_arr], dtype=np.int64
                )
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

        X_tr = _assemble(uids_tr, items_tr, split="train")
        X_va = _assemble(uids_va, items_va, split="val")
        logger.info("X_tr shape=%s X_va shape=%s", X_tr.shape, X_va.shape)

        cat_feature_idx: list[int] = []
        cat_col_names = [
            f"x_{f}" for f in active_features if f in CATEGORICAL_FEATURES
        ]
        if cat_col_names:
            cat_feature_idx = [list(X_tr.columns).index(c) for c in cat_col_names]
            for c in cat_col_names:
                X_tr[c] = X_tr[c].astype(np.int64)
                X_va[c] = X_va[c].astype(np.int64)

        lcfg = ListwiseCatBoostConfig(
            iterations=int(args.iterations),
            depth=int(args.depth),
            learning_rate=float(args.learning_rate),
            l2_leaf_reg=float(args.l2_leaf_reg),
            loss_function=str(args.loss_function),
            eval_metric="NDCG:top=10;type=Base",
            od_type="Iter",
            od_wait=int(args.od_wait),
            random_seed=seed,
            verbose=30,
            thread_count=-1,
        )
        model = train_listwise_ranker(
            X_train=X_tr,
            y_train=y_tr,
            group_ids_train=group_tr,
            X_val=X_va,
            y_val=y_va,
            group_ids_val=group_va,
            cat_feature_indices=cat_feature_idx,
            cfg=lcfg,
            out_dir=out_dir,
        )
        logger.info("Training done. best_iteration=%s", model.get_best_iteration())

        metrics_list = [
            "recall@10", "recall@100", "ndcg@10", "ndcg@100",
            "hitrate@10", "hitrate@100", "coverage@10", "coverage@100",
        ]
        if interaction_builder is None:
            metrics, ranked, targets_eval = _evaluate_no_interaction(
                model=model,
                item_feat_matrix=item_feats.matrix,
                user_feat_matrix=user_feats.matrix,
                uid_to_row=uid_to_row,
                test_uids=eval_uids,
                candidates_per_user=candidates_test,
                item_id_map=item_id_map,
                train_parquet_split_set=args.split_set,
                metrics_list=metrics_list,
                batch_size=int(args.eval_batch_size),
                K_for_ranking=int(args.K_for_ranking),
            )
        else:
            metrics, ranked, targets_eval = evaluate_listwise_rerank(
                model=model,
                item_feat_matrix=item_feats.matrix,
                user_feat_matrix=user_feats.matrix,
                uid_to_row=uid_to_row,
                test_uids=eval_uids,
                candidates_per_user=candidates_test,
                item_id_map=item_id_map,
                train_parquet_split_set=args.split_set,
                metrics_list=metrics_list,
                batch_size=int(args.eval_batch_size),
                K_for_ranking=int(args.K_for_ranking),
                interaction_builder=interaction_builder,
            )
        metrics["candidate_recall"] = {args.top_M: cand_recall_M}
        logger.info("metrics: %s", metrics)

        save_metrics(
            out_dir / "metrics.json",
            {
                "run_name": run_name,
                "experiment": "hard_negative_catboost_reranker",
                "variant": preset_id,
                "loss_function": str(args.loss_function),
                "preset_id": preset_id,
                "preset_name": preset_name,
                "compat_control": compat_control,
                "top_M": int(args.top_M),
                "group_size": int(args.group_size),
                "cohort": args.cohort,
                "exclude_all_user_positives": bool(args.exclude_all_user_positives),
                "active_interaction_features": list(active_features),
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


def _evaluate_no_interaction(
    *,
    model,
    item_feat_matrix,
    user_feat_matrix,
    uid_to_row,
    test_uids,
    candidates_per_user,
    item_id_map,
    train_parquet_split_set,
    metrics_list,
    batch_size,
    K_for_ranking,
):
    """Fallback evaluator for the ``stats_only`` preset (no interaction features)."""
    from tqdm import tqdm

    test_uids = np.asarray(test_uids, dtype=np.int64)
    candidates_per_user = np.asarray(candidates_per_user, dtype=np.int64)
    u_idx = np.asarray([uid_to_row[int(u)] for u in test_uids], dtype=np.int64)
    user_rows = user_feat_matrix[u_idx]
    n_users = test_uids.shape[0]
    M = int(candidates_per_user.shape[1])
    K_eff = min(K_for_ranking, M)
    ids_all = np.empty((n_users, K_eff), dtype=np.int64)
    scores_all = np.empty((n_users, K_eff), dtype=np.float32)

    d_user = user_rows.shape[1]
    d_item = item_feat_matrix.shape[1]

    for s in tqdm(range(0, n_users, batch_size), desc="Listwise rerank (stats_only)"):
        e = min(s + batch_size, n_users)
        B = e - s
        cand_block = candidates_per_user[s:e]
        user_block = np.repeat(user_rows[s:e], M, axis=0).astype(np.float32)
        item_block = item_feat_matrix[cand_block.reshape(-1)].astype(np.float32)
        buf = pd.concat(
            [
                pd.DataFrame(user_block, columns=[f"u_{k}" for k in range(d_user)]),
                pd.DataFrame(item_block, columns=[f"i_{k}" for k in range(d_item)]),
            ],
            axis=1,
        )
        raw = model.predict(buf).astype(np.float32).reshape(B, M)
        for b in range(B):
            cand = cand_block[b]
            order_id = np.argsort(cand, kind="stable")
            scores_by_id = raw[b, order_id]
            cand_by_id = cand[order_id]
            order_score = np.argsort(-scores_by_id, kind="stable")
            top = order_score[:K_eff]
            ids_all[s + b] = cand_by_id[top]
            scores_all[s + b] = scores_by_id[top]

    order = np.argsort(test_uids, kind="stable")
    test_uids_sorted = test_uids[order]
    ids_sorted = ids_all[order]
    scores_sorted = scores_all[order]
    device = torch.device("cpu")
    ranked = Ranked(
        user_ids=torch.from_numpy(test_uids_sorted),
        item_ids=torch.from_numpy(ids_sorted),
        scores=torch.from_numpy(scores_sorted),
        num_item_ids=item_id_map.n_items,
    )
    targets = build_targets(
        train_parquet_split_set, "test", item_id_map, device=device
    )
    eval_users_set = set(test_uids_sorted.tolist())
    keep_mask = torch.tensor(
        [int(u) in eval_users_set for u in targets.user_ids.cpu().numpy().tolist()],
        dtype=torch.bool,
    )
    if not bool(keep_mask.all().item()):
        targets = Targets(
            user_ids=targets.user_ids[keep_mask],
            item_ids=[
                t for t, k in zip(targets.item_ids, keep_mask.tolist(), strict=True) if k
            ],
        )
    metrics = calc_metrics(ranked, targets, metrics_list, show_progress=False)
    return metrics, ranked, targets


if __name__ == "__main__":
    raise SystemExit(main())
