"""Joint RQ-VAE and fusion-head training."""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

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
    USER_VECTORS_DIR,
    load_item_id_map,
    load_popularity,
    resolve_split_parquet,
)
from src.fusion import (  # noqa: E402
    FusionEvalDataset,  # noqa: F401  — used indirectly inside evaluate_fusion_with_context
    FusionTrainDataset,
    collate_fusion_train,
    evaluate_fusion_with_context,
)
from src.rqvae import (  # noqa: E402
    JointSASRecRQVAE,
    JointTrainer,
    JointTrainerConfig,
    RQVAEWithEncoder,
)
from src.sasrec import (  # noqa: E402
    EvalContext,
    SASRec,
    SampledSoftmaxLoss,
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

USER_CODES_DIR = ARTIFACTS_DIR / "user_codes"


def _load_frozen_sasrec(
    sasrec_run_dir: Path, n_items: int, device: torch.device
) -> SASRec:
    config_path = sasrec_run_dir / "config.yaml"
    ckpt_path = sasrec_run_dir / "model_best.pth"
    assert config_path.exists(), f"{config_path} missing"
    assert ckpt_path.exists(), f"{ckpt_path} missing"

    run_cfg = OmegaConf.load(config_path)
    assert run_cfg.item_source == "trainable", (
        f"joint trainer expects SASRec-ID (item_source=trainable); "
        f"{sasrec_run_dir} has {run_cfg.item_source!r}"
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


def _load_user_vectors(source_run: str) -> dict[str, dict[int, np.ndarray]]:
    """Return ``{split: {uid → (d_in,) float32}}`` for train/val/test."""
    source_dir = USER_VECTORS_DIR / source_run
    assert source_dir.exists(), f"{source_dir} missing (has SASRec-Content been extracted?)"
    out: dict[str, dict[int, np.ndarray]] = {}
    for split in ("train", "val", "test"):
        vecs_path = source_dir / f"{split}_vecs.npy"
        uids_path = source_dir / f"{split}_user_ids.npy"
        assert vecs_path.exists() and uids_path.exists(), (
            f"missing {vecs_path} or {uids_path}"
        )
        vecs = np.load(vecs_path).astype(np.float32, copy=False)
        uids = np.load(uids_path).astype(np.int64, copy=False)
        out[split] = {int(uid): vecs[i] for i, uid in enumerate(uids)}
    return out


def _flatten_metrics(nested: dict[str, dict[int, float]]) -> dict[str, float]:
    return {
        f"{name}@{k}": float(v)
        for name, per_k in nested.items()
        for k, v in per_k.items()
    }


def _extract_codes(
    model: JointSASRecRQVAE,
    user_vectors: dict[int, np.ndarray],
    batch_size: int,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(codes (N, D) int64, uids (N,) int64)``, sorted by uid ASC."""
    uids_sorted = sorted(user_vectors.keys())
    z = np.stack([user_vectors[u] for u in uids_sorted], axis=0)
    was_training = model.training
    model.eval()
    try:
        chunks: list[np.ndarray] = []
        for start in range(0, z.shape[0], batch_size):
            end = min(start + batch_size, z.shape[0])
            z_t = torch.from_numpy(z[start:end]).to(device)
            codes_t = model.rqvae.encode(z_t)
            chunks.append(codes_t.cpu().numpy().astype(np.int64))
    finally:
        model.train(was_training)
    codes = np.concatenate(chunks, axis=0)
    return codes, np.asarray(uids_sorted, dtype=np.int64)


@hydra.main(version_base=None, config_path="../configs", config_name="rqvae_joint")
def main(cfg: DictConfig) -> None:
    cudnn_det = bool(OmegaConf.select(cfg, "trainer.cudnn_deterministic", default=True))
    set_seed(cfg.trainer.seed, cudnn_deterministic=cudnn_det)
    device = resolve_device(cfg.trainer.device)
    use_cuda = device.type == "cuda"
    logger.info(
        f"run={cfg.run_name} seed={cfg.trainer.seed} split_set={cfg.data.split_set} "
        f"lambda_rec={cfg.trainer.lambda_rec} d_latent={cfg.model.d_latent} "
        f"D={cfg.model.D} K={cfg.model.K} device={device}"
    )

    item_map = load_item_id_map()
    popularity = load_popularity(ITEM_EMBEDDINGS_PARQUET, item_map)

    sasrec_run_dir = SAVED_DIR / cfg.sasrec_run_name
    sasrec = _load_frozen_sasrec(sasrec_run_dir, n_items=item_map.n_items, device=device)
    assert sasrec.d_model == int(cfg.model.d_in), (
        f"SASRec-ID d_model={sasrec.d_model} but cfg.model.d_in={cfg.model.d_in}; "
        f"z_u^content and SASRec-ID hidden must match in this layout"
    )

    user_vectors = _load_user_vectors(cfg.source_run)
    d_observed = next(iter(user_vectors["train"].values())).shape[0]
    assert d_observed == int(cfg.model.d_in), (
        f"z_u^content dim {d_observed} ≠ cfg.model.d_in={cfg.model.d_in}"
    )
    logger.info(
        f"z_u^content users: train={len(user_vectors['train'])} "
        f"val={len(user_vectors['val'])} test={len(user_vectors['test'])}"
    )

    rqvae = RQVAEWithEncoder(
        d_in=int(cfg.model.d_in),
        d_latent=int(cfg.model.d_latent),
        D=int(cfg.model.D),
        K=int(cfg.model.K),
        encoder_hidden_dims=list(cfg.model.encoder_hidden_dims),
        decoder_hidden_dims=list(cfg.model.decoder_hidden_dims),
        activation=str(cfg.model.activation),
        dropout=float(cfg.model.dropout),
        ema_decay=float(cfg.model.ema_decay),
        dead_code_threshold=float(cfg.model.dead_code_threshold),
        init_range=float(cfg.model.init_range),
        laplace_eps=float(cfg.model.laplace_eps),
    ).to(device)

    freeze_sasrec = bool(
        OmegaConf.select(cfg, "trainer.freeze_sasrec", default=True)
    )
    model = JointSASRecRQVAE(
        sasrec=sasrec, rqvae=rqvae, warm_start=True, freeze_sasrec=freeze_sasrec
    ).to(device)
    n_trainable_head = sum(
        p.numel() for p in list(model.rqvae.parameters()) + list(model.code_proj.parameters())
        if p.requires_grad
    )
    n_trainable_backbone = sum(
        p.numel() for p in model.sasrec.parameters() if p.requires_grad
    )
    logger.info(
        f"joint trainable params: head={n_trainable_head} backbone={n_trainable_backbone} "
        f"(freeze_sasrec={freeze_sasrec})"
    )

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
        user_codes=user_vectors["train"],
        max_seq_len=sasrec.max_seq_len,
    )
    logger.info(
        f"train users: {len(train_ds)} "
        f"(dropped {len(train_sequences) - len(train_ds)} without z_u^content or too-short)"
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

    run_dir = SAVED_DIR / cfg.run_name
    codes_dir = USER_CODES_DIR / cfg.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    codes_dir.mkdir(parents=True, exist_ok=True)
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
    val_codes = user_vectors["val"]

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

    trainer = JointTrainer(
        model=model,
        loss_fn=loss_fn,
        eval_fn=val_eval_fn,
        cfg=JointTrainerConfig(
            epochs=cfg.trainer.epochs,
            lr=cfg.trainer.lr,
            weight_decay=cfg.trainer.weight_decay,
            lr_backbone=OmegaConf.select(cfg, "trainer.lr_backbone", default=None),
            weight_decay_backbone=OmegaConf.select(
                cfg, "trainer.weight_decay_backbone", default=None
            ),
            grad_clip_norm=cfg.trainer.grad_clip_norm,
            log_every=cfg.trainer.log_every,
            eval_every=cfg.trainer.eval_every,
            early_stopping_patience=cfg.trainer.early_stopping_patience,
            tuning_metric=cfg.trainer.tuning_metric,
            commitment_cost=cfg.trainer.commitment_cost,
            lambda_rec=cfg.trainer.lambda_rec,
            min_utilization=cfg.trainer.min_utilization,
            dead_code_reset_every=cfg.trainer.dead_code_reset_every,
            kmeans_init=cfg.trainer.kmeans_init,
            kmeans_n_iters=cfg.trainer.kmeans_n_iters,
        ),
        save_dir=run_dir,
        device=device,
        writer=writer,
    )

    try:
        trainer.fit(train_loader)

        k_values = list(cfg.data.k_values)
        metric_names = [f"{m}@{k}" for m in cfg.data.metrics for k in k_values]
        test_ctx = EvalContext.build(item_map, cfg.data.split_set, "test")

        results: dict[str, object] = {}
        per_user_rows: list[dict[str, float | int | str]] = []
        for split, ctx in (("val", val_ctx), ("test", test_ctx)):
            codes_split = user_vectors[split]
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

        for split in ("train", "val", "test"):
            codes_arr, uids_arr = _extract_codes(
                model,
                user_vectors[split],
                batch_size=cfg.trainer.eval_batch_size,
                device=device,
            )
            np.save(codes_dir / f"{split}_codes.npy", codes_arr)
            np.save(codes_dir / f"{split}_user_ids.npy", uids_arr)

        utilization = model.rqvae.utilization()
        results["utilization"] = utilization
        results["lambda_rec"] = float(cfg.trainer.lambda_rec)
        results["d_latent"] = int(cfg.model.d_latent)
        results["best_val_metric"] = float(trainer.best_metric)
        results["best_step"] = int(trainer.best_step)

        save_metrics(run_dir / "metrics.json", results)
        pl.DataFrame(per_user_rows).write_parquet(run_dir / "per_user.parquet")

        (codes_dir / "extraction.json").write_text(
            json.dumps(
                {
                    "source_run": cfg.source_run,
                    "rqvae_run": cfg.run_name,
                    "D": int(cfg.model.D),
                    "K": int(cfg.model.K),
                    "d_latent": int(cfg.model.d_latent),
                    "lambda_rec": float(cfg.trainer.lambda_rec),
                    "seed": int(cfg.trainer.seed),
                    "best_val_metric": float(trainer.best_metric),
                    "utilization": utilization,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )

        if writer is not None:
            writer.set_step(trainer.step, mode="final")
            flat_final: dict[str, float] = {}
            for split_name, split_metrics in results.items():
                if not isinstance(split_metrics, dict):
                    continue
                for metric_name, per_k in split_metrics.items():
                    if not isinstance(per_k, dict):
                        continue
                    for k_val, v in per_k.items():
                        flat_final[f"{split_name}/{metric_name}@{k_val}"] = float(v)
            flat_final["best_val_metric"] = float(trainer.best_metric)
            flat_final["best_step"] = float(trainer.best_step)
            for i, u in enumerate(utilization):
                flat_final[f"util/level_{i}"] = float(u)
            writer.add_scalars(flat_final)
            writer.set_summary(
                {
                    **{f"final/{k}": v for k, v in flat_final.items()},
                    "best/val_metric": float(trainer.best_metric),
                    "best/step": int(trainer.best_step),
                }
            )

        logger.info(
            f"DONE. run_dir={run_dir} codes_dir={codes_dir} "
            f"best val/{cfg.trainer.tuning_metric}={trainer.best_metric:.5f} "
            f"utilization={['%.2f' % u for u in utilization]}"
        )
    finally:
        if writer is not None:
            writer.finish()


if __name__ == "__main__":
    main()
