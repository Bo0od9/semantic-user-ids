"""Train hierarchical spherical k-means semantic user IDs."""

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

from research.hskmeans.analysis import prefix_neighbor_capture  # noqa: E402
from research.hskmeans.extract import extract_and_save_codes  # noqa: E402
from research.hskmeans.model import HSKMeansQuantizer  # noqa: E402
from research.hskmeans.trainer import HSKMeansTrainerConfig, fit_hskmeans  # noqa: E402
from src.data import USER_VECTORS_DIR  # noqa: E402
from src.rqvae.analysis import (  # noqa: E402
    code_collision_stats,
    level_contribution_stats,
    neighbor_overlap,
    prefix_stats,
    reconstruction_stats,
    run_model_on_vectors,
)
from src.rqvae.dataset import load_user_vectors  # noqa: E402
from src.utils.io import save_metrics  # noqa: E402
from src.utils.seed import resolve_device, set_seed  # noqa: E402


logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

RESEARCH_ROOT = REPO_ROOT / "research" / "hskmeans"
SAVED_DIR = RESEARCH_ROOT / "saved"
USER_CODES_DIR = RESEARCH_ROOT / "artifacts" / "user_codes"
DEFAULT_NEIGHBOR_KS = [10, 50]


def _branching_from_cfg(cfg: DictConfig) -> list[int]:
    raw = cfg.model.branching
    if isinstance(raw, int):
        return [int(raw)]
    return [int(k) for k in raw]


def _branching_tag(branching: list[int]) -> str:
    return "-".join(str(k) for k in branching)


def _run_name(cfg: DictConfig, branching: list[int]) -> str:
    configured = OmegaConf.select(cfg, "run_name", default=None)
    if configured:
        return str(configured)
    return (
        f"hskmeans_B{_branching_tag(branching)}"
        f"_m{int(cfg.trainer.min_cluster_size)}_seed{int(cfg.trainer.seed)}"
    )


def _eval_split(
    model: HSKMeansQuantizer,
    vecs: np.ndarray,
    split: str,
    batch_size: int,
    device: torch.device,
    neighbor_ks: list[int],
) -> dict[str, object]:
    packed = run_model_on_vectors(model, vecs, batch_size=batch_size, device=device)
    rec = reconstruction_stats(packed["z"], packed["z_q"])
    prefix = prefix_stats(packed["codes"], D=model.D)
    coll = code_collision_stats(packed["codes"])
    contrib = level_contribution_stats(
        packed["quantized_per_level"],
        packed["residuals_per_level"],
        packed["z"],
    )

    neigh: dict[str, float] = {}
    capture: list[dict[str, object]] = []
    if split in ("val", "test"):
        for k in neighbor_ks:
            if vecs.shape[0] > k:
                neigh[f"overlap@{k}"] = neighbor_overlap(packed["z"], packed["z_q"], k=k)
        capture = prefix_neighbor_capture(
            packed["z"],
            packed["codes"],
            neighbor_ks=[k for k in neighbor_ks if vecs.shape[0] > k],
        )

    return {
        "reconstruction": rec,
        "level_contributions": contrib,
        "prefix": prefix,
        "collisions": coll,
        "neighbor_overlap": neigh,
        "prefix_neighbor_capture": capture,
    }


@hydra.main(version_base=None, config_path="../configs", config_name="hskmeans")
def main(cfg: DictConfig) -> None:
    cudnn_det = bool(OmegaConf.select(cfg, "trainer.cudnn_deterministic", default=True))
    set_seed(int(cfg.trainer.seed), cudnn_deterministic=cudnn_det)
    device = resolve_device(str(cfg.trainer.device))

    branching = _branching_from_cfg(cfg)
    run_name = _run_name(cfg, branching)
    cfg.run_name = run_name
    branch_tag = _branching_tag(branching)

    source_dir = USER_VECTORS_DIR / str(cfg.source_run)
    assert source_dir.exists(), f"source vectors not found: {source_dir}"

    train_vecs, _train_uids = load_user_vectors(
        source_dir / "train_vecs.npy", source_dir / "train_user_ids.npy"
    )
    val_vecs, _val_uids = load_user_vectors(
        source_dir / "val_vecs.npy", source_dir / "val_user_ids.npy"
    )
    d_input = int(train_vecs.shape[1])
    logger.info(
        "run=%s branching=%s min_cluster_size=%s train=%s val=%s d=%d device=%s",
        run_name,
        branching,
        int(cfg.trainer.min_cluster_size),
        train_vecs.shape,
        val_vecs.shape,
        d_input,
        device,
    )

    model = HSKMeansQuantizer(d=d_input, branching=branching)
    trainer_cfg = HSKMeansTrainerConfig(
        seed=int(cfg.trainer.seed),
        n_init=int(cfg.trainer.n_init),
        max_iter=int(cfg.trainer.max_iter),
        min_cluster_size=int(cfg.trainer.min_cluster_size),
    )
    fit_result = fit_hskmeans(model, train_vecs, trainer_cfg)
    model = model.to(device)

    run_dir = SAVED_DIR / run_name
    codes_dir = USER_CODES_DIR / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    with open(run_dir / "config.yaml", "w", encoding="utf-8") as f:
        f.write(OmegaConf.to_yaml(cfg))

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "D": int(model.D),
            "branching": branching,
            "branching_tag": branch_tag,
            "nodes_per_level": list(model.nodes_per_level),
            "code_vocab_size": int(model.code_vocab_size),
            "d": int(d_input),
            "min_cluster_size": int(cfg.trainer.min_cluster_size),
            "source_run": str(cfg.source_run),
            "seed": int(cfg.trainer.seed),
        },
        run_dir / "model_best.pth",
    )

    neighbor_ks = [int(k) for k in OmegaConf.select(cfg, "eval.neighbor_ks", default=DEFAULT_NEIGHBOR_KS)]
    analysis: dict[str, object] = {
        "run_name": run_name,
        "tokenizer": "hskmeans",
        "source_run": str(cfg.source_run),
        "D": int(model.D),
        "branching": branching,
        "branching_tag": branch_tag,
        "nodes_per_level": list(model.nodes_per_level),
        "code_vocab_size": int(model.code_vocab_size),
        "leaf_vocab_size": int(model.nodes_per_level[-1]),
        "min_cluster_size": int(cfg.trainer.min_cluster_size),
        "seed": int(cfg.trainer.seed),
        "d": d_input,
        "neighbor_ks": neighbor_ks,
        "splits": {},
    }

    sources: dict[str, np.ndarray] = {"train": train_vecs, "val": val_vecs}
    test_vecs_path = source_dir / "test_vecs.npy"
    if test_vecs_path.exists():
        test_vecs, _ = load_user_vectors(test_vecs_path, source_dir / "test_user_ids.npy")
        sources["test"] = test_vecs

    for split, vecs in sources.items():
        logger.info("eval split=%s n=%d", split, vecs.shape[0])
        analysis["splits"][split] = _eval_split(
            model=model,
            vecs=vecs,
            split=split,
            batch_size=int(cfg.trainer.eval_batch_size),
            device=device,
            neighbor_ks=neighbor_ks,
        )

    metrics = {
        "train_recon_mse": fit_result.train_recon_mse,
        "train_mean_cos": fit_result.train_mean_cos,
        "branching": branching,
        "branching_tag": branch_tag,
        "nodes_per_level": list(model.nodes_per_level),
        "effective_branching_per_level": fit_result.effective_branching_per_level,
        "code_vocab_size": int(model.code_vocab_size),
        "leaf_vocab_size": int(model.nodes_per_level[-1]),
        "min_cluster_size": int(cfg.trainer.min_cluster_size),
        "D": int(model.D),
        "seed": int(cfg.trainer.seed),
        "source_run": str(cfg.source_run),
    }
    save_metrics(run_dir / "metrics.json", metrics)
    save_metrics(run_dir / "analysis.json", analysis)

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
                "run": run_name,
                "tokenizer": "hskmeans",
                "D": int(model.D),
                "branching": branching,
                "branching_tag": branch_tag,
                "nodes_per_level": list(model.nodes_per_level),
                "code_vocab_size": int(model.code_vocab_size),
                "leaf_vocab_size": int(model.nodes_per_level[-1]),
                "min_cluster_size": int(cfg.trainer.min_cluster_size),
                "seed": int(cfg.trainer.seed),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    logger.info("DONE. run_dir=%s codes_dir=%s", run_dir, codes_dir)


if __name__ == "__main__":
    main()
