"""Train the whitened RQ-VAE."""

from __future__ import annotations

import json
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

from research.semantic_ids.preprocess import Whitening  # noqa: E402
from research.semantic_ids.whitened_model import WhitenedRQVAE  # noqa: E402
from src.data import USER_VECTORS_DIR  # noqa: E402
from src.rqvae import (  # noqa: E402
    RQVAE,
    RQVAETrainer,
    TrainerConfig,
    UserVectorDataset,
    collate_vectors,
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

RESEARCH_ROOT = REPO_ROOT / "research" / "semantic_ids"
SAVED_DIR = RESEARCH_ROOT / "saved"
ARTIFACTS_DIR = RESEARCH_ROOT / "artifacts"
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


def _k_tag(raw_K) -> tuple[list[int], str]:
    if isinstance(raw_K, int):
        ks = [int(raw_K)]
        return ks, str(raw_K)
    ks_list = [int(k) for k in raw_K]
    tag = str(ks_list[0]) if all(k == ks_list[0] for k in ks_list) else "-".join(str(k) for k in ks_list)
    return ks_list, tag


MAIN_CONFIGS_DIR = REPO_ROOT / "configs"
LOCAL_CONFIGS_DIR = RESEARCH_ROOT / "configs"


@hydra.main(
    version_base=None,
    config_path=str(LOCAL_CONFIGS_DIR),
    config_name="rqvae_whitened",
)
def main(cfg: DictConfig) -> None:
    cudnn_det = bool(OmegaConf.select(cfg, "trainer.cudnn_deterministic", default=True))
    set_seed(cfg.trainer.seed, cudnn_deterministic=cudnn_det)
    device = resolve_device(cfg.trainer.device)
    use_cuda = device.type == "cuda"

    source_dir = USER_VECTORS_DIR / cfg.source_run
    assert source_dir.exists(), f"source vectors not found: {source_dir}"

    ks, k_tag = _k_tag(cfg.model.K)
    if len(ks) == 1:
        ks = [ks[0]] * int(cfg.model.D)
    assert len(ks) == int(cfg.model.D), (
        f"model.K length {len(ks)} != model.D={cfg.model.D}"
    )

    if not isinstance(cfg.model.K, int):
        import re
        cfg.run_name = re.sub(r"K\[[^\]]*\]", f"K{k_tag}", str(cfg.run_name))
    bits_per_user = sum(np.log2(k) for k in ks)
    logger.info(
        f"[whitened] D={cfg.model.D} K={ks} ({bits_per_user:.0f} bits) "
        f"seed={cfg.trainer.seed} source_run={cfg.source_run} "
        f"whitening={cfg.whitening.mode} device={device} run_name={cfg.run_name}"
    )

    train_vecs, train_uids = load_user_vectors(
        source_dir / "train_vecs.npy", source_dir / "train_user_ids.npy"
    )
    val_vecs, val_uids = load_user_vectors(
        source_dir / "val_vecs.npy", source_dir / "val_user_ids.npy"
    )
    d_input = int(train_vecs.shape[1])
    logger.info(
        f"loaded vectors: train={train_vecs.shape}, val={val_vecs.shape}, d={d_input}"
    )

    whit = Whitening.fit(train_vecs, mode=cfg.whitening.mode, eps=float(cfg.whitening.eps))
    rt_err = whit.roundtrip_error(train_vecs[:1024])
    logger.info(f"whitening fit done (mode={whit.mode}); roundtrip_err≈{rt_err:.2e}")

    inner = RQVAE(
        d=d_input,
        D=int(cfg.model.D),
        K=ks,
        ema_decay=float(cfg.model.ema_decay),
        dead_code_threshold=float(cfg.model.dead_code_threshold),
        init_range=float(cfg.model.init_range),
        laplace_eps=float(cfg.model.laplace_eps),
    )
    model = WhitenedRQVAE(inner=inner, whitening=whit).to(device)

    train_loader = _build_loader(
        train_vecs, train_uids,
        batch_size=cfg.trainer.batch_size, shuffle=True,
        num_workers=int(cfg.trainer.num_workers) if use_cuda else 0,
        use_cuda=use_cuda,
    )
    val_loader = _build_loader(
        val_vecs, val_uids,
        batch_size=cfg.trainer.eval_batch_size, shuffle=False,
        num_workers=int(cfg.trainer.num_workers) if use_cuda else 0,
        use_cuda=use_cuda,
    )

    run_dir = SAVED_DIR / cfg.run_name
    codes_dir = USER_CODES_DIR / cfg.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    with open(run_dir / "config.yaml", "w", encoding="utf-8") as f:
        f.write(OmegaConf.to_yaml(cfg))

    trainer = RQVAETrainer(
        model=model,  # type: ignore[arg-type]  — протокол совпадает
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
        writer=None,
    )

    trainer.fit(train_loader, val_loader=val_loader)

    whit.save(run_dir / "transform.npz")

    @torch.no_grad()
    def _eval_split(vecs: np.ndarray, name: str) -> dict[str, object]:
        z_t = torch.from_numpy(vecs).to(device)
        out = model(z_t)
        zq_input = model.reconstruct_input_space(out["codes"])
        recon_input = float(((zq_input - z_t) ** 2).mean().item())
        codes = out["codes"].cpu().numpy()
        entropies: list[float] = []
        for d in range(codes.shape[1]):
            _, counts = np.unique(codes[:, d], return_counts=True)
            p = counts / counts.sum()
            entropies.append(float(-(p * np.log2(p + 1e-12)).sum()))
        return {
            "recon_mse": recon_input,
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
        "whitening": {
            "mode": whit.mode,
            "eps": whit.eps,
            "roundtrip_err_train": rt_err,
        },
        "wrapper_kind": "whitened_rqvae",
    }
    test_vecs_path = source_dir / "test_vecs.npy"
    if test_vecs_path.exists():
        test_vecs, _ = load_user_vectors(test_vecs_path, source_dir / "test_user_ids.npy")
        results["test"] = _eval_split(test_vecs, "test")

    save_metrics(run_dir / "metrics.json", results)
    logger.info(
        f"final (INPUT-space recon): train={results['train']['recon_mse']:.5f} "
        f"val={results['val']['recon_mse']:.5f} "
        f"util={['%.2f' % u for u in results['utilization']]}"
    )

    codes_dir.mkdir(parents=True, exist_ok=True)
    for split in ("train", "val", "test"):
        vp = source_dir / f"{split}_vecs.npy"
        up = source_dir / f"{split}_user_ids.npy"
        if not vp.exists():
            continue
        vecs_s = np.load(vp).astype(np.float32, copy=False)
        uids_s = np.load(up).astype(np.int64, copy=False)
        chunks: list[np.ndarray] = []
        for start in range(0, vecs_s.shape[0], int(cfg.trainer.eval_batch_size)):
            end = min(start + int(cfg.trainer.eval_batch_size), vecs_s.shape[0])
            z = torch.from_numpy(vecs_s[start:end]).to(device)
            with torch.no_grad():
                c = model.encode(z)
            chunks.append(c.cpu().numpy().astype(np.int64))
        codes_arr = np.concatenate(chunks, axis=0)
        np.save(codes_dir / f"{split}_codes.npy", codes_arr)
        np.save(codes_dir / f"{split}_user_ids.npy", uids_s)

    (codes_dir / "extraction.json").write_text(
        json.dumps(
            {
                "source_run": cfg.source_run,
                "rqvae_run": cfg.run_name,
                "kind": "whitened_rqvae",
                "whitening_mode": whit.mode,
                "D": int(cfg.model.D),
                "K_per_level": ks,
                "K": int(ks[0]),
                "k_tag": k_tag,
                "bits_per_user": float(bits_per_user),
                "seed": int(cfg.trainer.seed),
                "best_val_recon_whitened_space": float(trainer.best_val_recon),
            },
            indent=2,
        ) + "\n",
        encoding="utf-8",
    )

    logger.info(f"DONE. run_dir={run_dir} codes_dir={codes_dir}")


if __name__ == "__main__":
    main()
