"""Train the RK-Means quantizer (plain or decorrelated)."""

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

from research.rkmeans.extract import extract_and_save_codes  # noqa: E402
from research.rkmeans.model import RKMeansQuantizer  # noqa: E402
from research.rkmeans.trainer import RKMeansTrainerConfig, fit_rkmeans  # noqa: E402
from src.data import USER_VECTORS_DIR  # noqa: E402
from src.rqvae.dataset import load_user_vectors  # noqa: E402
from src.utils.io import save_metrics  # noqa: E402
from src.utils.seed import resolve_device, set_seed  # noqa: E402


logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

RESEARCH_ROOT = REPO_ROOT / "research" / "rkmeans"
SAVED_DIR = RESEARCH_ROOT / "saved"
USER_CODES_DIR = RESEARCH_ROOT / "artifacts" / "user_codes"


@hydra.main(version_base=None, config_path="../configs", config_name="rkmeans")
def main(cfg: DictConfig) -> None:
    cudnn_det = bool(OmegaConf.select(cfg, "trainer.cudnn_deterministic", default=True))
    set_seed(cfg.trainer.seed, cudnn_deterministic=cudnn_det)
    device = resolve_device(cfg.trainer.device)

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
        new_name = cfg.run_name.replace("${model.K}", k_tag)
        cfg.run_name = new_name

    bits_per_user = sum(np.log2(k) for k in ks)
    decorr = bool(cfg.model.decorrelate)
    logger.info(
        f"D={cfg.model.D} K={ks} decorrelate={decorr} bits={bits_per_user:.0f} "
        f"seed={cfg.trainer.seed} source_run={cfg.source_run} "
        f"run_name={cfg.run_name} device={device}"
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

    model = RKMeansQuantizer(
        d=d_input,
        D=int(cfg.model.D),
        K=ks,
        decorrelate=decorr,
    ).to(device)

    trainer_cfg = RKMeansTrainerConfig(
        seed=int(cfg.trainer.seed),
        n_init=int(cfg.trainer.n_init),
        max_iter=int(cfg.trainer.max_iter),
        whitening_eps=float(cfg.trainer.whitening_eps),
        whitening_mode=str(cfg.trainer.whitening_mode),
    )
    result = fit_rkmeans(model, train_vecs, trainer_cfg)

    @torch.no_grad()
    def _eval_split(vecs: np.ndarray) -> dict[str, object]:
        model.eval()
        out = model(torch.from_numpy(vecs).to(device))
        recon = float(((out["z_q"] - torch.from_numpy(vecs).to(device)) ** 2).mean().item())
        codes = out["codes"].cpu().numpy()
        entropies: list[float] = []
        for d in range(codes.shape[1]):
            _, counts = np.unique(codes[:, d], return_counts=True)
            p = counts / counts.sum()
            entropies.append(float(-(p * np.log2(p + 1e-12)).sum()))
        utils = []
        for d in range(codes.shape[1]):
            utils.append(float(len(np.unique(codes[:, d])) / ks[d]))
        return {
            "recon_mse": recon,
            "code_entropy_per_level": entropies,
            "code_utilization_per_level": utils,
            "n_users": int(codes.shape[0]),
        }

    run_dir = SAVED_DIR / cfg.run_name
    codes_dir = USER_CODES_DIR / cfg.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    with open(run_dir / "config.yaml", "w", encoding="utf-8") as f:
        f.write(OmegaConf.to_yaml(cfg))

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "D": int(cfg.model.D),
            "K_per_level": ks,
            "decorrelate": decorr,
            "d": d_input,
        },
        run_dir / "model_best.pth",
    )

    results: dict[str, object] = {
        "train": _eval_split(train_vecs),
        "val": _eval_split(val_vecs),
        "final_recon_mse_train": result.final_recon_mse,
        "per_level_utilization_train": result.per_level_utilization,
        "per_level_inertia_train": result.per_level_inertia,
        "per_level_residual_energy_train": result.per_level_residual_energy,
        "D": int(cfg.model.D),
        "K_per_level": ks,
        "K": int(ks[0]),
        "k_tag": k_tag,
        "decorrelate": decorr,
        "whitening_mode": trainer_cfg.whitening_mode if decorr else None,
        "bits_per_user": float(bits_per_user),
        "seed": int(cfg.trainer.seed),
        "source_run": str(cfg.source_run),
    }

    test_vecs_path = source_dir / "test_vecs.npy"
    if test_vecs_path.exists():
        test_vecs, _ = load_user_vectors(
            test_vecs_path, source_dir / "test_user_ids.npy"
        )
        results["test"] = _eval_split(test_vecs)

    save_metrics(run_dir / "metrics.json", results)
    logger.info(
        f"final: train_recon={results['train']['recon_mse']:.5f} "  # type: ignore[index]
        f"val_recon={results['val']['recon_mse']:.5f} "  # type: ignore[index]
        f"util={['%.2f' % u for u in result.per_level_utilization]}"
    )

    extract_and_save_codes(
        model=model,
        vectors_dir=source_dir,
        out_dir=codes_dir,
        batch_size=int(cfg.trainer.eval_batch_size),
        device=device,
    )
    (codes_dir / "extraction.json").write_text(
        json.dumps(
            {
                "source_run": str(cfg.source_run),
                "run": str(cfg.run_name),
                "tokenizer": "rkmeans_decorr" if decorr else "rkmeans",
                "D": int(cfg.model.D),
                "K_per_level": ks,
                "K": int(ks[0]),
                "k_tag": k_tag,
                "bits_per_user": float(bits_per_user),
                "seed": int(cfg.trainer.seed),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    logger.info(f"DONE. run_dir={run_dir} codes_dir={codes_dir}")


if __name__ == "__main__":
    main()
