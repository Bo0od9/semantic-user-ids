"""Train a FusionModel."""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import cast

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import hydra  # noqa: E402
import numpy as np  # noqa: E402
import polars as pl  # noqa: E402
import torch  # noqa: E402
from omegaconf import DictConfig, OmegaConf  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

from src.data import (  # noqa: E402
    ARTIFACTS_DIR,
    ITEM_EMBEDDINGS_PARQUET,
    SAVED_DIR,
    load_item_id_map,
    load_popularity,
    resolve_split_parquet,
)
from src.fusion import (  # noqa: E402
    FusionEvalDataset,  # noqa: F401  re-exported for parity; dataset built inside eval
    FusionMode,
    FusionModel,
    FusionTrainDataset,
    FusionTrainer,
    LearnableHierarchicalCodes,
    PrecomputedVectors,
    build_permuted_user_codes,
    collate_fusion_train,
    evaluate_fusion_with_context,
)
from src.sasrec import (  # noqa: E402
    EvalContext,
    SASRec,
    SampledSoftmaxLoss,
    TrainerConfig,
    load_user_sequences,
)
from src.utils.io import save_metrics  # noqa: E402
from src.utils.seed import resolve_device, set_seed  # noqa: E402


logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


def _load_frozen_sasrec(
    sasrec_run_dir: Path,
    n_items: int,
    device: torch.device,
) -> SASRec:
    """Reconstruct SASRec-ID architecture from run's config.yaml and load best checkpoint."""
    config_path = sasrec_run_dir / "config.yaml"
    ckpt_path = sasrec_run_dir / "model_best.pth"
    assert config_path.exists(), f"{config_path} missing — has SASRec-ID been trained?"
    assert ckpt_path.exists(), f"{ckpt_path} missing"

    run_cfg = OmegaConf.load(config_path)
    assert run_cfg.item_source == "trainable", (
        f"fusion §3.1/§3.2 expects SASRec-ID (item_source=trainable); "
        f"{sasrec_run_dir} has item_source={run_cfg.item_source!r}"
    )

    model = SASRec(
        n_items=n_items,
        max_seq_len=run_cfg.model.max_seq_len,
        d_model=run_cfg.model.d_model,
        n_heads=run_cfg.model.n_heads,
        n_layers=run_cfg.model.n_layers,
        item_source="trainable",
        audio_embeddings=None,
        dim_feedforward=run_cfg.model.dim_feedforward,
        dropout=run_cfg.model.dropout,
        layer_norm_eps=run_cfg.model.layer_norm_eps,
        init_range=run_cfg.model.init_range,
    ).to(device)

    state = torch.load(ckpt_path, map_location=device, weights_only=True)
    model.load_state_dict(state["model_state_dict"])
    model.eval()
    logger.info(f"loaded frozen SASRec-ID from {ckpt_path}")
    return model


def _build_user_codes(
    cfg: DictConfig,
) -> tuple[dict[str, dict[int, np.ndarray]], int]:
    """Return ``({split: {uid → np.ndarray}}, d_code)``."""
    kind = cfg.model.code_source.kind
    out: dict[str, dict[int, np.ndarray]] = {}

    if kind == "learnable":
        run_name = cfg.rqvae_run_name
        codes_base_raw = OmegaConf.select(cfg, "user_codes_dir", default=None)
        if codes_base_raw:
            p = Path(codes_base_raw)
            codes_base = p if p.is_absolute() else REPO_ROOT / p
        else:
            codes_base = ARTIFACTS_DIR / "user_codes"
        codes_dir = codes_base / run_name
        assert codes_dir.exists(), (
            f"{codes_dir} missing — has tokenizer been trained for {run_name}?"
        )
        variant = str(cfg.codes_variant)
        assert variant in ("real", "permuted"), (
            f"codes_variant must be 'real' or 'permuted', got {variant!r}"
        )
        permute_seed_base = int(cfg.permute_seed)

        for split in ("train", "val", "test"):
            codes_path = codes_dir / f"{split}_codes.npy"
            uids_path = codes_dir / f"{split}_user_ids.npy"
            assert codes_path.exists() and uids_path.exists(), (
                f"missing {codes_path} or {uids_path}"
            )
            codes = np.load(codes_path).astype(np.int64)
            uids = np.load(uids_path).astype(np.int64)
            assert codes.shape[0] == uids.shape[0]

            if variant == "permuted":
                split_seed = permute_seed_base + {"train": 0, "val": 1, "test": 2}[split]
                codes = build_permuted_user_codes(codes, seed=split_seed)

            out[split] = {int(uid): codes[i] for i, uid in enumerate(uids)}

        d_code = int(cfg.model.d_code)
        return out, d_code

    if kind == "precomputed":
        source_cfg = cfg.model.code_source.source
        source_type = str(source_cfg.type)

        if source_type == "pca":
            pca_run = str(source_cfg.pca_run_name)
            k = int(source_cfg.k_components)
            pca_dir = ARTIFACTS_DIR / "pca" / pca_run
            assert pca_dir.exists(), f"{pca_dir} missing"

            for split in ("train", "val", "test"):
                projs = np.load(pca_dir / f"projections_{split}.npy").astype(np.float32)
                uids = np.load(pca_dir / f"user_ids_{split}.npy").astype(np.int64)
                assert projs.shape[0] == uids.shape[0]
                assert projs.shape[1] >= k, (
                    f"PCA run {pca_run} has {projs.shape[1]} components, need k={k}"
                )
                projs = projs[:, :k].copy()
                out[split] = {int(uid): projs[i] for i, uid in enumerate(uids)}

            return out, k

        if source_type == "rqvae_frozen":
            rqvae_run = str(source_cfg.rqvae_run_name)
            import torch as _torch
            codebook_path = SAVED_DIR / rqvae_run / "model_best.pth"
            codes_dir = ARTIFACTS_DIR / "user_codes" / rqvae_run
            assert codebook_path.exists(), f"{codebook_path} missing"
            assert codes_dir.exists(), f"{codes_dir} missing"

            state = _torch.load(codebook_path, map_location="cpu", weights_only=True)
            _sd_candidates = (
                ("rq_state_dict", ""),
                ("model_state_dict", ""),
                ("model_state_dict", "rqvae.rq."),
                ("model_state_dict", "rq."),
            )
            codebooks: list[np.ndarray] | None = None
            for sd_key, prefix in _sd_candidates:
                if sd_key not in state:
                    continue
                sd = state[sd_key]
                pattern_start = f"{prefix}codebooks."
                level_keys = sorted(
                    k for k in sd if k.startswith(pattern_start) and k.endswith(".codebook")
                )
                if level_keys:
                    codebooks = [sd[k].numpy().astype(np.float32) for k in level_keys]
                    break
            assert codebooks is not None, (
                f"codebooks not found in {codebook_path}; tried keys "
                f"{[f'{k}:{p}codebooks.*' for k, p in _sd_candidates]}"
            )
            d_rqvae = codebooks[0].shape[-1]

            for split in ("train", "val", "test"):
                codes = np.load(codes_dir / f"{split}_codes.npy").astype(np.int64)
                uids = np.load(codes_dir / f"{split}_user_ids.npy").astype(np.int64)
                assert codes.shape[0] == uids.shape[0]
                z_q = np.zeros((codes.shape[0], d_rqvae), dtype=np.float32)
                for d_level, cb in enumerate(codebooks):
                    z_q += cb[codes[:, d_level]]
                out[split] = {int(uid): z_q[i] for i, uid in enumerate(uids)}

            return out, d_rqvae

        if source_type == "hskmeans_frozen":
            import torch as _torch
            hskm_run = str(source_cfg.hskmeans_run_name)
            hskm_base_raw = OmegaConf.select(
                cfg,
                "model.code_source.source.hskmeans_base",
                default="research/hskmeans",
            )
            p = Path(hskm_base_raw)
            hskm_base = p if p.is_absolute() else REPO_ROOT / p
            ckpt_path = hskm_base / "saved" / hskm_run / "model_best.pth"
            codes_dir = hskm_base / "artifacts" / "user_codes" / hskm_run
            assert ckpt_path.exists(), f"{ckpt_path} missing"
            assert codes_dir.exists(), f"{codes_dir} missing"

            state = _torch.load(ckpt_path, map_location="cpu", weights_only=True)
            sd = state["model_state_dict"]
            D_hskm = int(state["D"])
            recon_last_key = f"recon_centroids_{D_hskm - 1}"
            assert recon_last_key in sd, (
                f"{recon_last_key} not in hskmeans state dict {list(sd.keys())}"
            )
            recon_last = sd[recon_last_key].numpy().astype(np.float32)
            d_hskm = int(recon_last.shape[-1])

            variant = str(OmegaConf.select(cfg, "codes_variant", default="real"))
            assert variant in ("real", "permuted"), (
                f"codes_variant must be 'real' or 'permuted', got {variant!r}"
            )
            permute_seed_base = int(OmegaConf.select(cfg, "permute_seed", default=0))

            for split in ("train", "val", "test"):
                codes = np.load(codes_dir / f"{split}_codes.npy").astype(np.int64)
                uids = np.load(codes_dir / f"{split}_user_ids.npy").astype(np.int64)
                assert codes.shape[0] == uids.shape[0]
                assert codes.shape[1] == D_hskm, (
                    f"codes shape {codes.shape} not compatible with D={D_hskm}"
                )
                if variant == "permuted":
                    split_seed = (
                        permute_seed_base + {"train": 0, "val": 1, "test": 2}[split]
                    )
                    codes = build_permuted_user_codes(codes, seed=split_seed)
                z_q = recon_last[codes[:, -1]]
                out[split] = {int(uid): z_q[i] for i, uid in enumerate(uids)}

            return out, d_hskm

        raise ValueError(f"Unknown precomputed source type: {source_type!r}")

    raise ValueError(f"Unknown code_source.kind: {kind!r}")


def _build_code_source(cfg: DictConfig, d_code: int) -> torch.nn.Module:
    kind = cfg.model.code_source.kind
    if kind == "learnable":
        init_range = float(
            OmegaConf.select(cfg, "model.code_source.init_range", default=0.02)
        )
        return LearnableHierarchicalCodes(
            D=int(cfg.model.code_source.D),
            K=int(cfg.model.code_source.K),
            d_code=d_code,
            init_range=init_range,
        )
    if kind == "precomputed":
        return PrecomputedVectors(vectors=torch.zeros(1, d_code))
    raise ValueError(f"Unknown code_source.kind: {kind!r}")


def _flatten_metrics(nested: dict[str, dict[int, float]]) -> dict[str, float]:
    return {
        f"{name}@{k}": float(v) for name, per_k in nested.items() for k, v in per_k.items()
    }


@hydra.main(version_base=None, config_path="../configs")
def main(cfg: DictConfig) -> None:
    cudnn_det = bool(OmegaConf.select(cfg, "trainer.cudnn_deterministic", default=True))
    set_seed(cfg.trainer.seed, cudnn_deterministic=cudnn_det)
    device = resolve_device(cfg.trainer.device)
    use_cuda = device.type == "cuda"
    logger.info(
        f"model={cfg.model_name} run={cfg.run_name} "
        f"split_set={cfg.data.split_set} seed={cfg.trainer.seed} device={device}"
    )

    item_map = load_item_id_map()
    popularity = load_popularity(ITEM_EMBEDDINGS_PARQUET, item_map)

    sasrec_run_dir = SAVED_DIR / cfg.sasrec_run_name
    sasrec = _load_frozen_sasrec(sasrec_run_dir, n_items=item_map.n_items, device=device)

    user_codes_per_split, d_code = _build_user_codes(cfg)
    logger.info(
        f"codes kind={cfg.model.code_source.kind} "
        f"d_code={d_code} "
        f"variant={OmegaConf.select(cfg, 'codes_variant', default='n/a')}"
    )

    code_source = _build_code_source(cfg, d_code=d_code).to(device)
    fusion_mode_raw = str(
        OmegaConf.select(cfg, "model.fusion_mode", default="residual_add")
    )
    fusion_mode = cast(FusionMode, fusion_mode_raw)
    model = FusionModel(
        sasrec=sasrec, code_source=code_source, fusion_mode=fusion_mode
    ).to(device)
    logger.info(f"fusion_mode={fusion_mode}")
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"fusion trainable params: {n_trainable}")

    loss_fn = SampledSoftmaxLoss(
        item_encoder=model.sasrec.item_encoder,
        n_items=item_map.n_items,
        popularity=popularity,
        n_uniform=cfg.trainer.n_uniform_negatives,
        init_temperature=cfg.trainer.init_temperature,
        max_n_pos_per_step=int(
            OmegaConf.select(cfg, "trainer.max_n_pos_per_step", default=0)
        ),
    ).to(device)

    train_sequences = load_user_sequences(
        [resolve_split_parquet(cfg.data.split_set, "train")], item_map
    )
    train_ds = FusionTrainDataset(
        sequences=train_sequences,
        user_codes=user_codes_per_split["train"],
        max_seq_len=sasrec.max_seq_len,
    )
    logger.info(
        f"train users: {len(train_ds)} "
        f"(dropped {len(train_sequences) - len(train_ds)} without codes or too-short history)"
    )

    num_workers = int(cfg.trainer.num_workers) if use_cuda else 0
    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.trainer.batch_size,
        collate_fn=collate_fusion_train,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=use_cuda,
        persistent_workers=(use_cuda and num_workers > 0),
        drop_last=False,
    )

    save_base_raw = OmegaConf.select(cfg, "save_dir_base", default=None)
    if save_base_raw:
        p = Path(save_base_raw)
        save_base = p if p.is_absolute() else REPO_ROOT / p
    else:
        save_base = SAVED_DIR
    run_dir = save_base / cfg.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    with open(run_dir / "config.yaml", "w", encoding="utf-8") as f:
        f.write(OmegaConf.to_yaml(cfg))

    writer = None
    if cfg.wandb.enabled:
        from src.logger import WandBWriter

        project_config = OmegaConf.to_container(cfg, resolve=True, throw_on_missing=True)
        writer = WandBWriter(
            project_config=project_config,
            project_name=cfg.wandb.project,
            entity=cfg.wandb.entity,
            run_name=cfg.run_name,
            mode=cfg.wandb.mode,
            tags=list(cfg.wandb.tags),
        )

    val_ctx = EvalContext.build(item_map, cfg.data.split_set, "val")
    val_codes = user_codes_per_split["val"]

    def val_eval_fn(inst: torch.nn.Module) -> dict[str, float]:
        out = evaluate_fusion_with_context(
            inst,  # type: ignore[arg-type]
            item_id_map=item_map,
            ctx=val_ctx,
            user_codes=val_codes,
            max_seq_len=sasrec.max_seq_len,
            batch_size=cfg.trainer.eval_batch_size,
            device=device,
            metric_names=[cfg.trainer.tuning_metric],
            primary_k=int(cfg.data.primary_k),
            show_progress=False,
        )
        return _flatten_metrics(out["metrics"])

    code_wd_raw = OmegaConf.select(cfg, "trainer.code_weight_decay", default=None)
    code_weight_decay = float(code_wd_raw) if code_wd_raw is not None else None

    trainer = FusionTrainer(
        model=model,
        loss_fn=loss_fn,
        eval_fn=val_eval_fn,
        cfg=TrainerConfig(
            epochs=cfg.trainer.epochs,
            lr=cfg.trainer.lr,
            weight_decay=cfg.trainer.weight_decay,
            grad_clip_norm=cfg.trainer.grad_clip_norm,
            eval_every=cfg.trainer.eval_every,
            early_stopping_patience=cfg.trainer.early_stopping_patience,
            tuning_metric=cfg.trainer.tuning_metric,
            log_every=cfg.trainer.log_every,
        ),
        save_dir=run_dir,
        device=device,
        writer=writer,
        code_weight_decay=code_weight_decay,
    )

    try:
        trainer.fit(train_loader)

        k_values = list(cfg.data.k_values)
        metric_names = [f"{m}@{k}" for m in cfg.data.metrics for k in k_values]

        test_ctx = EvalContext.build(item_map, cfg.data.split_set, "test")
        test_codes = user_codes_per_split["test"]

        results: dict[str, object] = {}
        per_user_rows: list[dict[str, float | int | str]] = []
        for split, ctx, codes_split in (
            ("val", val_ctx, val_codes),
            ("test", test_ctx, test_codes),
        ):
            out = evaluate_fusion_with_context(
                model,
                item_id_map=item_map,
                ctx=ctx,
                user_codes=codes_split,
                max_seq_len=sasrec.max_seq_len,
                batch_size=cfg.trainer.eval_batch_size,
                device=device,
                metric_names=metric_names,
                primary_k=int(cfg.data.primary_k),
                show_progress=False,
            )
            results[split] = out["metrics"]
            uids = out["per_user"]["user_ids"]
            recall = out["per_user"]["recall"]
            ndcg = out["per_user"]["ndcg"]
            for uid, r, n in zip(uids.tolist(), recall.tolist(), ndcg.tolist(), strict=True):
                per_user_rows.append(
                    {"split": split, "uid": int(uid), "recall": float(r), "ndcg": float(n)}
                )

        save_metrics(run_dir / "metrics.json", results)
        pl.DataFrame(per_user_rows).write_parquet(run_dir / "per_user.parquet")

        if writer is not None:
            writer.set_step(trainer.step, mode="final")
            flat_final: dict[str, float] = {}
            for split_name, split_metrics in results.items():
                for metric_name, per_k in split_metrics.items():
                    for k_val, v in per_k.items():
                        flat_final[f"{split_name}/{metric_name}@{k_val}"] = float(v)
            flat_final["best_val_metric"] = float(trainer.best_metric)
            flat_final["best_step"] = float(trainer.best_step)
            flat_final["total_steps"] = float(trainer.step)
            writer.add_scalars(flat_final)
            writer.set_summary(
                {
                    **{f"final/{key}": value for key, value in flat_final.items()},
                    "best/val_metric": float(trainer.best_metric),
                    "best/step": int(trainer.best_step),
                    "config/weight_decay": float(cfg.trainer.weight_decay),
                    "config/code_weight_decay": float(trainer.code_weight_decay),
                }
            )

        logger.info(
            f"DONE. run_dir={run_dir} best val {cfg.trainer.tuning_metric}={trainer.best_metric:.5f}"
        )
    finally:
        if writer is not None:
            writer.finish()


if __name__ == "__main__":
    main()
