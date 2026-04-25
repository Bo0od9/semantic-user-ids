"""Train RQ-VAE on ``z_u^content`` vectors."""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import hydra  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from omegaconf import DictConfig, OmegaConf  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

from src.data import (  # noqa: E402
    ARTIFACTS_DIR,
    SAVED_DIR,
    USER_VECTORS_DIR,
)
from src.rqvae import (  # noqa: E402
    RQVAE,
    RQVAETrainer,
    TrainerConfig,
    UserVectorDataset,
    collate_vectors,
    extract_and_save_codes,
    load_user_vectors,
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


def _build_loader(
    vecs: np.ndarray,
    uids: np.ndarray,
    batch_size: int,
    shuffle: bool,
    num_workers: int,
    use_cuda: bool,
) -> DataLoader:
    ds = UserVectorDataset(vectors=vecs, user_ids=uids)
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=collate_vectors,
        num_workers=num_workers,
        pin_memory=use_cuda,
    )


@hydra.main(version_base=None, config_path="../configs", config_name="rqvae")
def main(cfg: DictConfig) -> None:
    cudnn_det = bool(OmegaConf.select(cfg, "trainer.cudnn_deterministic", default=True))
    set_seed(cfg.trainer.seed, cudnn_deterministic=cudnn_det)
    device = resolve_device(cfg.trainer.device)
    use_cuda = device.type == "cuda"

    source_dir = USER_VECTORS_DIR / cfg.source_run
    assert source_dir.exists(), f"source vectors not found: {source_dir}"

    raw_K = cfg.model.K
    if isinstance(raw_K, int):
        ks: list[int] = [int(raw_K)] * int(cfg.model.D)
        k_tag = str(raw_K)
    else:
        ks = [int(k) for k in raw_K]
        assert len(ks) == int(cfg.model.D), (
            f"model.K is a list of length {len(ks)} but model.D={cfg.model.D}"
        )
        k_tag = str(ks[0]) if all(k == ks[0] for k in ks) else "-".join(str(k) for k in ks)
    if not isinstance(raw_K, int) and (k_tag != str(raw_K)):
        cfg.run_name = f"rqvae_D{cfg.model.D}_K{k_tag}_seed{cfg.trainer.seed}"
    bits_per_user = sum(np.log2(k) for k in ks)
    logger.info(
        f"D={cfg.model.D} K={ks} ({bits_per_user:.0f} bits) "
        f"seed={cfg.trainer.seed} source_run={cfg.source_run} device={device} "
        f"run_name={cfg.run_name}"
    )

    train_vecs, train_uids = load_user_vectors(
        source_dir / "train_vecs.npy", source_dir / "train_user_ids.npy"
    )
    val_vecs, val_uids = load_user_vectors(
        source_dir / "val_vecs.npy", source_dir / "val_user_ids.npy"
    )
    d_input = train_vecs.shape[1]
    logger.info(
        f"loaded vectors: train={train_vecs.shape}, val={val_vecs.shape}, d={d_input}"
    )
    if train_vecs.shape[0] < cfg.trainer.batch_size:
        logger.warning(
            f"batch_size={cfg.trainer.batch_size} >= n_train={train_vecs.shape[0]}; "
            f"each epoch is a single batch — k-means init will see the full dataset"
        )

    model = RQVAE(
        d=d_input,
        D=cfg.model.D,
        K=ks,
        ema_decay=cfg.model.ema_decay,
        dead_code_threshold=cfg.model.dead_code_threshold,
        init_range=cfg.model.init_range,
        laplace_eps=cfg.model.laplace_eps,
    ).to(device)

    train_loader = _build_loader(
        train_vecs, train_uids,
        batch_size=cfg.trainer.batch_size,
        shuffle=True,
        num_workers=int(cfg.trainer.num_workers) if use_cuda else 0,
        use_cuda=use_cuda,
    )
    val_loader = _build_loader(
        val_vecs, val_uids,
        batch_size=cfg.trainer.eval_batch_size,
        shuffle=False,
        num_workers=int(cfg.trainer.num_workers) if use_cuda else 0,
        use_cuda=use_cuda,
    )

    run_dir = SAVED_DIR / cfg.run_name
    codes_dir = USER_CODES_DIR / cfg.run_name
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

    trainer = RQVAETrainer(
        model=model,
        cfg=TrainerConfig(
            epochs=cfg.trainer.epochs,
            commitment_cost=cfg.trainer.commitment_cost,
            kmeans_init=cfg.trainer.kmeans_init,
            kmeans_n_iters=cfg.trainer.kmeans_n_iters,
            log_every=cfg.trainer.log_every,
            early_stopping_patience=cfg.trainer.early_stopping_patience,
            min_utilization=cfg.trainer.min_utilization,
            dead_code_reset_every=cfg.trainer.dead_code_reset_every,
        ),
        save_dir=run_dir,
        device=device,
        writer=writer,
    )

    try:
        trainer.fit(train_loader, val_loader=val_loader)

        @torch.no_grad()
        def _eval_split(vecs: np.ndarray, name: str) -> dict[str, object]:
            z_t = torch.from_numpy(vecs).to(device)
            out = model(z_t)
            recon = float(((out["z_q"] - z_t) ** 2).mean().item())
            codes = out["codes"].cpu().numpy()
            entropies: list[float] = []
            for d in range(codes.shape[1]):
                _, counts = np.unique(codes[:, d], return_counts=True)
                p = counts / counts.sum()
                entropies.append(float(-(p * np.log2(p + 1e-12)).sum()))
            return {
                "recon_mse": recon,
                "code_entropy_per_level": entropies,
                "n_users": int(codes.shape[0]),
            }

        results = {
            "train": _eval_split(train_vecs, "train"),
            "val": _eval_split(val_vecs, "val"),
            "utilization": model.utilization(),
            "best_val_recon": float(trainer.best_val_recon),
            "best_step": int(trainer.best_step),
            "D": int(cfg.model.D),
            "K_per_level": ks,
            "K": int(ks[0]),
            "k_tag": k_tag,
            "max_entropy_bits_per_level": [float(np.log2(k)) for k in ks],
            "bits_per_user": float(bits_per_user),
            "n_resets_per_level": list(trainer.cumulative_resets_per_level),
            "n_resets_total": int(sum(trainer.cumulative_resets_per_level)),
        }
        test_vecs_path = source_dir / "test_vecs.npy"
        if test_vecs_path.exists():
            test_vecs, _ = load_user_vectors(
                test_vecs_path, source_dir / "test_user_ids.npy"
            )
            results["test"] = _eval_split(test_vecs, "test")

        save_metrics(run_dir / "metrics.json", results)
        logger.info(
            f"final: train_recon={results['train']['recon_mse']:.5f} "
            f"val_recon={results['val']['recon_mse']:.5f} "
            f"util={['%.2f' % u for u in results['utilization']]}"
        )

        extract_and_save_codes(
            model=model,
            vectors_dir=source_dir,
            out_dir=codes_dir,
            batch_size=cfg.trainer.eval_batch_size,
            device=device,
        )
        (codes_dir / "extraction.json").write_text(
            json.dumps(
                {
                    "source_run": cfg.source_run,
                    "rqvae_run": cfg.run_name,
                    "D": int(cfg.model.D),
                    "K_per_level": ks,
                    "K": int(ks[0]),
                    "k_tag": k_tag,
                    "bits_per_user": float(bits_per_user),
                    "seed": int(cfg.trainer.seed),
                    "best_val_recon": float(trainer.best_val_recon),
                },
                indent=2,
            ) + "\n",
            encoding="utf-8",
        )

        if writer is not None:
            flat: dict[str, float] = {
                "final/train_recon": float(results["train"]["recon_mse"]),
                "final/val_recon": float(results["val"]["recon_mse"]),
                "final/best_val_recon": float(trainer.best_val_recon),
                "final/best_step": float(trainer.best_step),
            }
            for i, u in enumerate(results["utilization"]):
                flat[f"final/util/level_{i}"] = float(u)
            for i, h in enumerate(results["train"]["code_entropy_per_level"]):
                flat[f"final/entropy/train/level_{i}"] = float(h)
            if "test" in results:
                flat["final/test_recon"] = float(results["test"]["recon_mse"])
            writer.set_step(trainer.step, mode="final")
            writer.add_scalars(flat)
            writer.set_summary(flat)

        logger.info(
            f"DONE. run_dir={run_dir} codes_dir={codes_dir}"
        )
    finally:
        if writer is not None:
            writer.finish()


if __name__ == "__main__":
    main()
