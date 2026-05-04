"""Train the compatibility reranker."""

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
    load_item_id_map,
    load_user_ids,
    resolve_split_parquet,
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


COMPAT_VARIANTS = (
    "stats_only",
    "compat_real",
    "compat_permuted_user",
    "compat_permuted_item",
    "compat_random_hash_item",
    "compat_random_hash_user",
    "prefix_permuted_user",
)
COMPAT_PRESETS = (
    "compat_strong",
    "compat_full",
    "all_semantic_compat",
    "compat_strong_prefix",
    "prefix_only",
    "compat_adaptive",
    "compat_flat_strong",
    "compat_pq_strong",
    "compat_pq_strong_M2",
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--variant",
        type=str,
        choices=COMPAT_VARIANTS,
        default="compat_real",
    )
    p.add_argument(
        "--preset",
        type=str,
        choices=COMPAT_PRESETS,
        default="compat_strong",
    )
    p.add_argument("--split-set", type=str, default="full")
    p.add_argument("--n-positives-train", type=int, default=200_000)
    p.add_argument("--n-positives-val", type=int, default=20_000)
    p.add_argument("--n-negatives", type=int, default=4)
    p.add_argument("--test-user-subsample", type=int, default=1500)
    p.add_argument(
        "--eval-subsample-seed",
        type=int,
        default=42,
        help=(
            "RNG seed for selecting the test subsample. Fixed across seeds by "
            "default so multi-seed paired Wilcoxon (per pre-registration §4) "
            "operates on the SAME 1500 users on all sides — gives n=1500 "
            "rather than ~|seed_42 ∩ seed_43 ∩ seed_44|."
        ),
    )
    p.add_argument("--eval-batch-size", type=int, default=100)
    p.add_argument("--K-for-ranking", type=int, default=100)
    p.add_argument("--iterations", type=int, default=120)
    p.add_argument("--depth", type=int, default=6)
    p.add_argument("--learning-rate", type=float, default=0.08)
    p.add_argument("--l2-leaf-reg", type=float, default=3.0)
    p.add_argument("--od-wait", type=int, default=20)
    p.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Override output dir (default: saved/catboost_compat_<preset>_<variant>_<seed>/)",
    )
    p.add_argument(
        "--user-codes-run",
        type=str,
        default=None,
        help=(
            "Override user-side HSK run name "
            "(default: hskmeans_B16-8-8_m5_seed{seed}). "
            "For Sprint 5 graph substrate, pass e.g. "
            "'hsk_n2v_user_B16-8-8_m5_seed42' or 'louvain_user_D3_seed42'. "
            "For Sprint 7 flat/PQ/PCA: 'flat_kmeans_K4096_seed42' etc., "
            "and set --user-codes-dir to artifacts/user_codes."
        ),
    )
    p.add_argument(
        "--user-codes-dir",
        type=str,
        default=None,
        help=(
            "Override the directory containing the user-codes run. "
            "Default: research/hskmeans/artifacts/user_codes/. "
            "Sprint 7 flat / PQ / PCA codes live in artifacts/user_codes/."
        ),
    )
    p.add_argument(
        "--compat-run",
        type=str,
        default=None,
        help=(
            "Override compat tables run name "
            "(default: hsk_user_x_hsk_item_seed{seed}). For graph substrate: "
            "'hsk_n2v_user_x_hsk_n2v_item_seed42' or 'louvain_user_x_louvain_item_seed42'."
        ),
    )
    p.add_argument(
        "--substrate-tag",
        type=str,
        default=None,
        help=(
            "Substrate label appended to the run_name suffix "
            "(catboost_compat_<preset>_<variant>__substrate_<tag>_seed{seed}). "
            "Use 'n2v' or 'louvain' for Sprint 5; for Sprint 7 use "
            "'flat_K{K}', 'pq_M{M}K{K}', 'pca{D}_kmeans_K{K}'; omit for "
            "Sprint 2 back-compat."
        ),
    )
    p.add_argument(
        "--prefix-vocab-run",
        type=str,
        default=None,
        help=(
            "Prefix-vocab run name (default: seed{seed}). Required when "
            "preset includes any prefix_user_L* / prefix_item_L* feature."
        ),
    )
    p.add_argument(
        "--item-codes-run",
        type=str,
        default=None,
        help=(
            "Item-codes run name (default: hsk_content_B16-8-8_m5_seed{seed}). "
            "Required when preset includes prefix_item_L* features."
        ),
    )
    p.add_argument(
        "--use-a2-listens",
        action="store_true",
        help=(
            "Block D D2: Use train ∪ val for per-user listens (A2 protocol). "
            "Requires compat_run built with --source-splits train val "
            "(namespace 'a2_*'). Adds '__a2' tag to run_name."
        ),
    )
    p.add_argument(
        "--run-tag",
        type=str,
        default="",
        help=(
            "Optional tag suffix appended to run_name before _seed{seed} "
            "(e.g. 'a2', 'matched_large'). Used by Block D to differentiate "
            "saved/ subdirs that share preset/variant but use different "
            "compat tables / listens."
        ),
    )
    return p.parse_args(argv)


def _run_name(preset: str, variant: str, seed: int, substrate_tag: str | None, run_tag: str = "") -> str:
    suffix = f"__substrate_{substrate_tag}" if substrate_tag else ""
    tag = f"__{run_tag}" if run_tag else ""
    if variant == "stats_only":
        return f"catboost_compat_stats_only{suffix}{tag}_seed{seed}"
    return f"catboost_compat_{preset}_{variant}{suffix}{tag}_seed{seed}"


def _build_interaction_config(
    *,
    seed: int,
    variant: str,
    user_codes_run: str | None = None,
    compat_run: str | None = None,
    prefix_vocab_run: str | None = None,
    item_codes_run: str | None = None,
    use_a2_listens: bool = False,
) -> InteractionConfig:
    hskmeans_run = user_codes_run or f"hskmeans_B16-8-8_m5_seed{seed}"
    compat_run_name = compat_run or f"hsk_user_x_hsk_item_seed{seed}"
    return InteractionConfig(
        seed=seed,
        sasrec_content_run=f"sasrec_content_seed{seed}_mean",
        audio_centroid_run="audio_centroid",
        rqvae_run=f"rqvae_D4_K256_seed{seed}",
        codemf_run=f"codemf_3_7_seed{seed}",
        hskmeans_run=hskmeans_run,
        permute_features=variant == "prefix_permuted_user",
        compat_run=compat_run_name,
        compat_permute_user=variant == "compat_permuted_user",
        compat_permute_item=variant == "compat_permuted_item",
        compat_random_hash_item=variant == "compat_random_hash_item",
        compat_random_hash_user=variant == "compat_random_hash_user",
        prefix_vocab_run=prefix_vocab_run,
        item_codes_run=item_codes_run,
        use_a2_listens=use_a2_listens,
    )


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    seed = int(args.seed)
    variant = str(args.variant)
    preset = str(args.preset)

    substrate_tag = getattr(args, "substrate_tag", None)
    run_tag = str(getattr(args, "run_tag", "") or "")
    if getattr(args, "use_a2_listens", False) and "a2" not in run_tag:
        run_tag = f"a2_{run_tag}" if run_tag else "a2"
    if variant == "stats_only":
        active_preset = "stats_only"
        run_name = _run_name(preset, variant, seed, substrate_tag, run_tag=run_tag)
    else:
        if preset not in PRESETS:
            raise ValueError(f"Unknown preset {preset!r}; options: {sorted(PRESETS.keys())}")
        active_preset = preset
        run_name = _run_name(preset, variant, seed, substrate_tag, run_tag=run_tag)

    set_seed(seed, cudnn_deterministic=True)
    out_dir = args.out_dir or (_REPO_ROOT / "saved" / run_name)
    out_dir.mkdir(parents=True, exist_ok=True)

    effective_args_path = out_dir / "effective_args.json"
    with effective_args_path.open("w") as fh:
        json.dump({k: str(v) for k, v in sorted(vars(args).items())}, fh, indent=2)

    logger.info(
        "Sprint 2 compat reranker | run=%s seed=%d variant=%s preset=%s out=%s",
        run_name, seed, variant, active_preset,
        out_dir.relative_to(_REPO_ROOT) if out_dir.is_relative_to(_REPO_ROOT) else out_dir,
    )

    train_parquet = resolve_split_parquet(args.split_set, "train")
    val_parquet = resolve_split_parquet(args.split_set, "val")
    item_id_map = load_item_id_map()

    rqvae_run = f"rqvae_D4_K256_seed{seed}"
    hsk_run = args.user_codes_run or f"hskmeans_B16-8-8_m5_seed{seed}"
    compat_run = args.compat_run or f"hsk_user_x_hsk_item_seed{seed}"
    user_codes_root = (
        Path(args.user_codes_dir).resolve()
        if args.user_codes_dir
        else _REPO_ROOT / "research" / "hskmeans" / "artifacts" / "user_codes"
    )
    input_artifacts = [
        train_parquet,
        val_parquet,
        _REPO_ROOT / "artifacts" / "user_codes" / rqvae_run,
        _REPO_ROOT / "artifacts" / "compatibility" / compat_run,
        user_codes_root / hsk_run,
    ]
    input_artifacts = [p for p in input_artifacts if p.exists()]
    output_paths = [
        out_dir / "metrics.json",
        out_dir / "model.cbm",
        out_dir / "per_user_at10.npz",
        out_dir / "per_user_at100.npz",
    ]
    notes = f"variant={variant},preset={active_preset},run={run_name}"

    with record_run(
        experiment_id="compat_reranker",
        seed=seed,
        config_path=str(effective_args_path.relative_to(_REPO_ROOT)),
        output_paths=output_paths,
        input_artifacts=input_artifacts,
        notes=notes,
    ) as run:
        return _train_and_eval(
            args=args,
            seed=seed,
            variant=variant,
            active_preset=active_preset,
            run_name=run_name,
            out_dir=out_dir,
            train_parquet=train_parquet,
            val_parquet=val_parquet,
            item_id_map=item_id_map,
            run=run,
        )


def _train_and_eval(
    *,
    args,
    seed: int,
    variant: str,
    active_preset: str,
    run_name: str,
    out_dir: Path,
    train_parquet: Path,
    val_parquet: Path,
    item_id_map,
    run,
) -> int:
    logger.info("Computing item features (no audio)")
    item_feats = build_item_features(
        train_parquet=train_parquet,
        item_embeddings_parquet=ITEM_EMBEDDINGS_PARQUET,
        item_id_map=item_id_map,
        include_audio=False,
    )

    train_uids = load_user_ids(args.split_set, "train").cpu().numpy().astype(np.int64)
    val_uids = load_user_ids(args.split_set, "val").cpu().numpy().astype(np.int64)
    test_uids = load_user_ids(args.split_set, "test").cpu().numpy().astype(np.int64)
    all_uids = np.array(
        sorted(set(train_uids.tolist()) | set(val_uids.tolist()) | set(test_uids.tolist())),
        dtype=np.int64,
    )
    user_feats = build_user_features(train_parquet=train_parquet, uids=all_uids)
    uid_to_row = {int(uid): i for i, uid in enumerate(all_uids.tolist())}

    active_features = PRESETS[active_preset]
    interaction_builder: InteractionFeatureBuilder | None = None
    if active_features:
        prefix_vocab_run_eff = args.prefix_vocab_run
        item_codes_run_eff = args.item_codes_run
        if any(f in CATEGORICAL_FEATURES for f in active_features):
            prefix_vocab_run_eff = prefix_vocab_run_eff or f"seed{seed}"
            item_codes_run_eff = (
                item_codes_run_eff or f"hsk_content_B16-8-8_m5_seed{seed}"
            )
        ic = _build_interaction_config(
            seed=seed,
            variant=variant,
            user_codes_run=args.user_codes_run,
            compat_run=args.compat_run,
            prefix_vocab_run=prefix_vocab_run_eff,
            item_codes_run=item_codes_run_eff,
            use_a2_listens=bool(getattr(args, "use_a2_listens", False)),
        )
        rqvae_codes = load_user_codes_for_all(
            _REPO_ROOT / "artifacts" / "user_codes" / ic.rqvae_run,
            all_uids,
        )
        user_codes_root_for_load = (
            Path(args.user_codes_dir).resolve()
            if args.user_codes_dir
            else _REPO_ROOT / "research" / "hskmeans" / "artifacts" / "user_codes"
        )
        hsk_codes = load_user_codes_for_all(
            user_codes_root_for_load / ic.hskmeans_run,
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
            active_preset, list(active_features), ic.compat_variant_tag,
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

    def _assemble(u_arr: np.ndarray, i_arr: np.ndarray):
        x_inter = None
        x_names = None
        if interaction_builder is not None:
            u_idx = np.asarray([uid_to_row[int(u)] for u in u_arr], dtype=np.int64)
            x_inter = interaction_builder.compute_for_pairs(u_idx, i_arr)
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

    X_tr = _assemble(u_tr, i_tr)
    X_va = _assemble(u_va, i_va)
    logger.info("X_tr shape=%s X_va shape=%s", X_tr.shape, X_va.shape)

    cat_feature_idx: list[int] = []
    cat_col_names = [f"x_{f}" for f in active_features if f in CATEGORICAL_FEATURES]
    if cat_col_names:
        cat_feature_idx = [list(X_tr.columns).index(c) for c in cat_col_names]
        for c in cat_col_names:
            X_tr[c] = X_tr[c].astype(np.int64)
            X_va[c] = X_va[c].astype(np.int64)
        logger.info(
            "categorical columns: %s (indices %s)",
            cat_col_names,
            cat_feature_idx,
        )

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
        X_train=X_tr,
        y_train=y_tr,
        X_val=X_va,
        y_val=y_va,
        cat_feature_indices=cat_feature_idx,
        cfg=tcfg,
        out_dir=out_dir,
    )
    logger.info("Training done. best_iteration=%s", model.get_best_iteration())

    eval_uids = test_uids
    if int(args.test_user_subsample) > 0 and len(eval_uids) > int(args.test_user_subsample):
        rng_eval = np.random.default_rng(int(args.eval_subsample_seed))
        idx = rng_eval.choice(len(eval_uids), size=int(args.test_user_subsample), replace=False)
        eval_uids = np.sort(eval_uids[idx])

    metrics_list = [
        "recall@10", "recall@100", "ndcg@10", "ndcg@100",
        "hitrate@10", "hitrate@100", "coverage@10", "coverage@100",
    ]
    metrics, ranked, targets = evaluate_catboost_ranker(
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
    )
    logger.info("metrics: %s", metrics)

    save_metrics(
        out_dir / "metrics.json",
        {
            "run_name": run_name,
            "experiment": "sprint2_compat_reranker",
            "feature_preset": active_preset,
            "variant": variant,
            "compat_variant_tag": (
                interaction_builder.cfg.compat_variant_tag
                if interaction_builder is not None
                else "real"
            ),
            "seed": seed,
            "n_features_total": int(X_tr.shape[1]),
            "active_interaction_features": list(active_features),
            "best_iteration": int(model.get_best_iteration()),
            "n_eval_users": int(len(eval_uids)),
            "metrics": metrics,
        },
    )
    save_per_user(out_dir / "per_user_at10.npz", ranked=ranked, targets=targets, k=10)
    save_per_user(out_dir / "per_user_at100.npz", ranked=ranked, targets=targets, k=100)
    run.set_n_users(int(len(eval_uids)))
    logger.info("Done → %s", out_dir.relative_to(_REPO_ROOT) if out_dir.is_relative_to(_REPO_ROOT) else out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
