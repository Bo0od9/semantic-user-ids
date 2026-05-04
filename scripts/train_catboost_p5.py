"""Train the CatBoost ranker with interaction features."""

from __future__ import annotations

import logging
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import hydra  # noqa: E402
import numpy as np  # noqa: E402
from omegaconf import DictConfig, OmegaConf  # noqa: E402

from src.catboost_ranker import (  # noqa: E402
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
from src.utils.seed import set_seed  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


@hydra.main(version_base=None, config_path="../configs", config_name="catboost_p5")
def main(cfg: DictConfig) -> None:
    logger.info("Config:\n%s", OmegaConf.to_yaml(cfg))

    seed = int(cfg.trainer.seed)
    set_seed(seed, cudnn_deterministic=True)

    split_set = str(cfg.trainer.split_set)
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_parquet = resolve_split_parquet(split_set, "train")
    val_parquet = resolve_split_parquet(split_set, "val")
    item_id_map = load_item_id_map()

    logger.info("Computing item features (include_audio=%s)", bool(cfg.include_audio))
    item_feats = build_item_features(
        train_parquet=train_parquet,
        item_embeddings_parquet=ITEM_EMBEDDINGS_PARQUET,
        item_id_map=item_id_map,
        include_audio=bool(cfg.include_audio),
    )

    train_uids = load_user_ids(split_set, "train").cpu().numpy().astype(np.int64)
    val_uids = load_user_ids(split_set, "val").cpu().numpy().astype(np.int64)
    test_uids = load_user_ids(split_set, "test").cpu().numpy().astype(np.int64)
    all_uids = np.array(
        sorted(set(train_uids.tolist()) | set(val_uids.tolist()) | set(test_uids.tolist())),
        dtype=np.int64,
    )

    user_feats = build_user_features(train_parquet=train_parquet, uids=all_uids)
    uid_to_row = {int(uid): i for i, uid in enumerate(all_uids.tolist())}

    code_kind = str(cfg.code_kind)
    code_variant = str(cfg.code_variant)
    if code_kind == "none":
        codes_matrix = None
        D_codes = 0
    else:
        from src.catboost_ranker.features import build_codes_table
        codes_dir_cfg = Path(cfg.codes_dir)
        codes_dir = codes_dir_cfg if codes_dir_cfg.is_absolute() else _REPO_ROOT / codes_dir_cfg
        codes_dir = codes_dir / str(cfg.codes_run_name)
        assert codes_dir.exists(), f"Codes dir not found: {codes_dir}"
        codes_matrix, D_codes = build_codes_table(
            codes_dir=codes_dir,
            all_uids=all_uids,
            variant=code_variant,
            permute_seed=int(cfg.permute_seed),
        )

    feature_preset = str(cfg.feature_preset)
    if feature_preset not in PRESETS:
        raise ValueError(
            f"Unknown feature_preset {feature_preset!r}; "
            f"options: {sorted(PRESETS.keys())}"
        )
    active_features = PRESETS[feature_preset]
    interaction_builder: InteractionFeatureBuilder | None = None
    if active_features:
        rqvae_codes = load_user_codes_for_all(
            _REPO_ROOT / "artifacts" / "user_codes" / str(cfg.interactions.rqvae_run),
            all_uids,
        )
        hsk_codes = load_user_codes_for_all(
            _REPO_ROOT / "research" / "hskmeans" / "artifacts" / "user_codes" / str(cfg.interactions.hskmeans_run),
            all_uids,
        )
        ic = InteractionConfig(
            seed=seed,
            sasrec_content_run=str(cfg.interactions.sasrec_content_run),
            audio_centroid_run=str(cfg.interactions.audio_centroid_run),
            rqvae_run=str(cfg.interactions.rqvae_run),
            codemf_run=str(cfg.interactions.codemf_run),
            hskmeans_run=str(cfg.interactions.hskmeans_run),
            permute_features=str(cfg.features_variant) == "permuted",
        )
        interaction_builder = InteractionFeatureBuilder(
            cfg=ic,
            active_features=active_features,
            all_uids=all_uids,
            user_codes_rqvae=rqvae_codes,
            user_codes_hsk=hsk_codes,
            item_id_map=item_id_map,
            train_parquet=train_parquet,
            permute_seed=int(cfg.permute_seed),
        )
        logger.info(
            "Interaction features: preset=%s variant=%s features=%s",
            feature_preset, ic.variant_tag, list(active_features),
        )
    else:
        logger.info("No interaction features (preset=stats_only)")

    u_tr, i_tr, y_tr = build_training_frame(
        train_parquet=train_parquet,
        item_id_map=item_id_map,
        n_positives=int(cfg.trainer.n_positives_train),
        n_negatives=int(cfg.trainer.n_negatives),
        seed=seed,
    )
    u_va, i_va, y_va = build_training_frame(
        train_parquet=val_parquet,
        item_id_map=item_id_map,
        n_positives=int(cfg.trainer.n_positives_val),
        n_negatives=int(cfg.trainer.n_negatives),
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
            user_codes_matrix=codes_matrix,
            uid_to_row=uid_to_row,
            interaction_features=x_inter,
            interaction_feature_names=x_names,
        )

    X_tr = _assemble(u_tr, i_tr)
    X_va = _assemble(u_va, i_va)
    logger.info("X_tr shape=%s X_va shape=%s", X_tr.shape, X_va.shape)

    cat_feature_indices: list[int] = []
    if codes_matrix is not None:
        n_user = user_feats.matrix.shape[1]
        n_item = item_feats.n_features
        n_x = len(active_features) if interaction_builder is not None else 0
        cat_feature_indices = list(range(n_user + n_item + n_x, n_user + n_item + n_x + D_codes))

    loss_mode = str(cfg.loss_mode)
    if loss_mode == "logloss":
        loss_function = "Logloss"
        eval_metric = "Logloss"
    elif loss_mode == "yetirank":
        loss_function = "YetiRank"
        eval_metric = "NDCG:top=10"
    elif loss_mode == "pairlogit":
        loss_function = "PairLogit"
        eval_metric = "NDCG:top=10"
    else:
        raise ValueError(f"Unknown loss_mode {loss_mode!r}")

    tcfg = CatBoostTrainerConfig(
        iterations=int(cfg.model.iterations),
        depth=int(cfg.model.depth),
        learning_rate=float(cfg.model.learning_rate),
        l2_leaf_reg=float(cfg.model.l2_leaf_reg),
        loss_function=loss_function,
        eval_metric=eval_metric,
        od_type=str(cfg.model.od_type),
        od_wait=int(cfg.model.od_wait),
        random_seed=seed,
        verbose=int(cfg.model.verbose),
        thread_count=int(cfg.model.thread_count),
    )

    if loss_mode in ("yetirank", "pairlogit"):
        from catboost import CatBoostRanker, Pool
        order_tr = np.argsort(u_tr, kind="stable")
        order_va = np.argsort(u_va, kind="stable")
        X_tr_sorted = X_tr.iloc[order_tr].reset_index(drop=True)
        X_va_sorted = X_va.iloc[order_va].reset_index(drop=True)
        y_tr_sorted = y_tr[order_tr]
        y_va_sorted = y_va[order_va]
        gid_tr = u_tr[order_tr].astype(np.int64)
        gid_va = u_va[order_va].astype(np.int64)

        train_pool = Pool(
            X_tr_sorted, label=y_tr_sorted,
            cat_features=cat_feature_indices,
            group_id=gid_tr,
        )
        val_pool = Pool(
            X_va_sorted, label=y_va_sorted,
            cat_features=cat_feature_indices,
            group_id=gid_va,
        )
        model = CatBoostRanker(
            iterations=tcfg.iterations,
            depth=tcfg.depth,
            learning_rate=tcfg.learning_rate,
            l2_leaf_reg=tcfg.l2_leaf_reg,
            loss_function=tcfg.loss_function,
            eval_metric=tcfg.eval_metric,
            od_type=tcfg.od_type,
            od_wait=tcfg.od_wait,
            random_seed=tcfg.random_seed,
            thread_count=tcfg.thread_count,
            verbose=tcfg.verbose,
            train_dir=str(out_dir / "catboost_info"),
        )
        model.fit(train_pool, eval_set=val_pool, use_best_model=True)
        model.save_model(str(out_dir / "model.cbm"))
    else:
        model = train_catboost_ranker(
            X_train=X_tr,
            y_train=y_tr,
            X_val=X_va,
            y_val=y_va,
            cat_feature_indices=cat_feature_indices,
            cfg=tcfg,
            out_dir=out_dir,
        )
    logger.info("Training done. best_iteration=%s", model.get_best_iteration())

    test_subsample = int(cfg.trainer.get("test_user_subsample", 0))
    eval_uids = test_uids
    if test_subsample > 0 and len(eval_uids) > test_subsample:
        rng_eval = np.random.default_rng(seed + 100)
        idx = rng_eval.choice(len(eval_uids), size=test_subsample, replace=False)
        eval_uids = np.sort(eval_uids[idx])

    metrics_list = list(cfg.trainer.metrics)
    metrics, ranked, targets = evaluate_catboost_ranker(
        model=model,
        item_feat_matrix=item_feats.matrix,
        user_feat_matrix=user_feats.matrix,
        user_codes_matrix=codes_matrix,
        uid_to_row=uid_to_row,
        test_uids=eval_uids,
        item_id_map=item_id_map,
        train_parquet_split_set=split_set,
        metrics_list=metrics_list,
        batch_size=int(cfg.trainer.eval_batch_size),
        K_for_ranking=int(cfg.trainer.K_for_ranking),
        interaction_builder=interaction_builder,
    )
    logger.info("metrics: %s", metrics)

    save_metrics(
        out_dir / "metrics.json",
        {
            "run_name": str(cfg.run_name),
            "feature_preset": feature_preset,
            "features_variant": str(cfg.features_variant),
            "loss_mode": loss_mode,
            "code_kind": code_kind,
            "code_variant": code_variant,
            "include_audio": bool(cfg.include_audio),
            "seed": seed,
            "D_codes": D_codes,
            "n_features_total": int(X_tr.shape[1]),
            "active_interaction_features": list(active_features),
            "best_iteration": int(model.get_best_iteration()),
            "metrics": metrics,
        },
    )
    save_per_user(out_dir / "per_user_at10.npz", ranked=ranked, targets=targets, k=10)
    save_per_user(out_dir / "per_user_at100.npz", ranked=ranked, targets=targets, k=100)

    logger.info("Done → %s", out_dir)


if __name__ == "__main__":
    main()
