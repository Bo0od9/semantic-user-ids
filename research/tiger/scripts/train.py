"""Train the TIGER-style RQ-VAE for user semantic IDs."""

from __future__ import annotations

import logging
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))

import hydra  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from omegaconf import DictConfig, OmegaConf  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

from research.tiger.dataset import UserVectorDataset, load_user_splits  # noqa: E402
from research.tiger.quantize import QuantizeForwardMode  # noqa: E402
from research.tiger.tiger_rqvae import TigerRQVAE  # noqa: E402
from research.tiger.trainer import TigerTrainer, TigerTrainerConfig  # noqa: E402
from src.utils.io import save_metrics  # noqa: E402
from src.utils.seed import resolve_device, set_seed  # noqa: E402


logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

TIGER_ROOT = REPO_ROOT / "research" / "tiger"
SAVED_DIR = TIGER_ROOT / "saved"


def _resolve_forward_mode(name: str) -> QuantizeForwardMode:
    name = str(name).strip().lower()
    mapping = {m.value: m for m in QuantizeForwardMode}
    if name not in mapping:
        raise ValueError(
            f"unknown forward_mode={name!r}; allowed: {list(mapping.keys())}"
        )
    return mapping[name]


@hydra.main(
    version_base=None,
    config_path=str(TIGER_ROOT / "configs"),
    config_name="tiger_users",
)
def main(cfg: DictConfig) -> None:
    cudnn_det = bool(OmegaConf.select(cfg, "trainer.cudnn_deterministic", default=True))
    set_seed(cfg.trainer.seed, cudnn_deterministic=cudnn_det)
    device = resolve_device(cfg.trainer.device)

    run_name = str(cfg.run_name)
    run_dir = SAVED_DIR / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    with open(run_dir / "config.yaml", "w", encoding="utf-8") as f:
        f.write(OmegaConf.to_yaml(cfg))
    logger.info(
        f"run_name={run_name} run_dir={run_dir} device={device} source={cfg.source_run}"
    )

    splits = load_user_splits(str(cfg.source_run))
    train_split = splits["train"]
    val_split = splits.get("val")
    test_split = splits.get("test")
    logger.info(
        f"users: train={train_split.vecs.shape}"
        + (f", val={val_split.vecs.shape}" if val_split else "")
        + (f", test={test_split.vecs.shape}" if test_split else "")
    )

    if int(cfg.trainer.batch_size) >= train_split.vecs.shape[0]:
        logger.warning(
            f"batch_size={cfg.trainer.batch_size} >= n_train={train_split.vecs.shape[0]}; "
            f"every step will see the full dataset"
        )

    train_ds = UserVectorDataset(train_split.vecs, train_split.user_ids)
    val_loader = None
    if val_split is not None:
        val_ds = UserVectorDataset(val_split.vecs, val_split.user_ids)
    use_cuda = device.type == "cuda"
    train_loader = DataLoader(
        train_ds,
        batch_size=int(cfg.trainer.batch_size),
        shuffle=True,
        num_workers=int(cfg.trainer.num_workers) if use_cuda else 0,
        pin_memory=use_cuda,
        drop_last=False,
    )
    if val_split is not None:
        val_loader = DataLoader(
            val_ds,
            batch_size=int(cfg.trainer.eval_batch_size),
            shuffle=False,
            num_workers=int(cfg.trainer.num_workers) if use_cuda else 0,
            pin_memory=use_cuda,
            drop_last=False,
        )

    model = TigerRQVAE(
        input_dim=int(cfg.model.input_dim),
        embed_dim=int(cfg.model.embed_dim),
        hidden_dims=list(cfg.model.hidden_dims),
        codebook_size=int(cfg.model.codebook_size),
        n_layers=int(cfg.model.n_layers),
        commitment_weight=float(cfg.model.commitment_weight),
        do_kmeans_init=bool(cfg.model.do_kmeans_init),
        kmeans_n_iters=int(cfg.model.kmeans_n_iters),
        codebook_normalize=bool(cfg.model.codebook_normalize),
        sim_vq=bool(cfg.model.sim_vq),
        forward_mode=_resolve_forward_mode(cfg.model.forward_mode),
        encoder_dropout=float(cfg.model.encoder_dropout),
        encoder_normalize_out=bool(cfg.model.encoder_normalize_out),
    ).to(device)
    assert model.input_dim == train_split.vecs.shape[1], (
        f"model.input_dim={model.input_dim} ≠ user vector dim {train_split.vecs.shape[1]}; "
        f"проверь config.model.input_dim"
    )

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(
        f"model: input_dim={model.input_dim}, embed_dim={model.embed_dim}, "
        f"hidden={model.hidden_dims}, D={model.D}, K={model.Ks}, "
        f"params={n_params:,}, mode={model.forward_mode.value}"
    )

    writer = None
    if cfg.wandb.enabled:
        from src.logger import WandBWriter

        project_config = OmegaConf.to_container(cfg, resolve=True, throw_on_missing=True)
        writer = WandBWriter(
            project_config=project_config,
            project_name=cfg.wandb.project,
            entity=cfg.wandb.entity,
            run_name=run_name,
            mode=cfg.wandb.mode,
            tags=list(cfg.wandb.tags),
        )

    trainer = TigerTrainer(
        model=model,
        cfg=TigerTrainerConfig(
            epochs=int(cfg.trainer.epochs),
            learning_rate=float(cfg.trainer.learning_rate),
            weight_decay=float(cfg.trainer.weight_decay),
            log_every=int(cfg.trainer.log_every),
            eval_every_epochs=int(cfg.trainer.eval_every_epochs),
            early_stopping_patience=int(cfg.trainer.early_stopping_patience),
            gumbel_temperature=float(cfg.trainer.gumbel_temperature),
            grad_clip=float(cfg.trainer.grad_clip),
        ),
        save_dir=run_dir,
        device=device,
        writer=writer,
    )

    try:
        trainer.fit(train_loader, val_loader=val_loader)

        @torch.no_grad()
        def _eval_split(vecs: np.ndarray) -> dict[str, object]:
            model.eval()
            x = torch.from_numpy(vecs).to(device)
            chunk = int(cfg.trainer.eval_batch_size)
            recon_sum_in = 0.0
            recon_sum_lat = 0.0
            n = 0
            codes_chunks: list[np.ndarray] = []
            for s in range(0, x.shape[0], chunk):
                e = min(s + chunk, x.shape[0])
                out = model(x[s:e], gumbel_t=1.0)
                recon_sum_in += ((out.x_hat - x[s:e]) ** 2).mean().item() * (e - s)
                recon_sum_lat += ((out.z_q_latent - out.z_encoded) ** 2).mean().item() * (e - s)
                n += e - s
                codes_chunks.append(out.codes.cpu().numpy())
            codes_np = np.concatenate(codes_chunks, axis=0)
            entropies = []
            for d in range(codes_np.shape[1]):
                _, counts = np.unique(codes_np[:, d], return_counts=True)
                p = counts / counts.sum()
                entropies.append(float(-(p * np.log2(p + 1e-12)).sum()))
            return {
                "recon_mse_input": recon_sum_in / max(n, 1),
                "recon_mse_latent": recon_sum_lat / max(n, 1),
                "code_entropy_per_level": entropies,
                "n_users": int(codes_np.shape[0]),
            }

        results: dict[str, object] = {
            "train": _eval_split(train_split.vecs),
            "best_val_recon": float(trainer.best_val_recon),
            "best_step": int(trainer.best_step),
            "D": model.D,
            "K_per_level": model.Ks,
            "embed_dim": model.embed_dim,
            "input_dim": model.input_dim,
            "hidden_dims": model.hidden_dims,
            "forward_mode": model.forward_mode.value,
            "max_entropy_bits_per_level": [float(np.log2(k)) for k in model.Ks],
            "source_run": str(cfg.source_run),
        }
        if val_split is not None:
            results["val"] = _eval_split(val_split.vecs)
        if test_split is not None:
            results["test"] = _eval_split(test_split.vecs)
        save_metrics(run_dir / "metrics.json", results)
        train_m = results["train"]
        val_m = results.get("val", {})
        logger.info(
            f"final: train_recon_in={train_m['recon_mse_input']:.5f} "
            + (f"val_recon_in={val_m['recon_mse_input']:.5f}" if val_m else "")
        )

        if writer is not None:
            flat: dict[str, float] = {
                "final/train_recon_input": float(train_m["recon_mse_input"]),
                "final/best_val_recon": float(trainer.best_val_recon),
            }
            if val_m:
                flat["final/val_recon_input"] = float(val_m["recon_mse_input"])
            writer.set_step(trainer.step, mode="final")
            writer.add_scalars(flat)
            writer.set_summary(flat)

        logger.info(f"DONE. run_dir={run_dir}")
    finally:
        if writer is not None:
            writer.finish()


if __name__ == "__main__":
    main()
