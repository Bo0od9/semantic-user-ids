"""Diagnostics for the TIGER-style RQ-VAE on user semantic IDs."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402

from research.tiger.dataset import load_user_splits  # noqa: E402
from research.tiger.quantize import QuantizeForwardMode  # noqa: E402
from research.tiger.tiger_rqvae import TigerRQVAE  # noqa: E402
from src.rqvae.analysis import (  # noqa: E402
    code_collision_stats,
    level_contribution_stats,
    neighbor_overlap,
    prefix_stats,
    reconstruction_stats,
)
from src.utils.io import save_metrics  # noqa: E402
from src.utils.seed import resolve_device  # noqa: E402


logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


TIGER_ROOT = REPO_ROOT / "research" / "tiger"
SAVED_DIR = TIGER_ROOT / "saved"


def _load_model(run_dir: Path, device: torch.device) -> tuple[TigerRQVAE, dict]:
    cfg = OmegaConf.load(run_dir / "config.yaml")
    state = torch.load(run_dir / "model_best.pth", map_location=device, weights_only=True)
    model = TigerRQVAE(
        input_dim=int(cfg.model.input_dim),
        embed_dim=int(cfg.model.embed_dim),
        hidden_dims=list(cfg.model.hidden_dims),
        codebook_size=int(cfg.model.codebook_size),
        n_layers=int(cfg.model.n_layers),
        commitment_weight=float(cfg.model.commitment_weight),
        do_kmeans_init=False,
        codebook_normalize=bool(cfg.model.codebook_normalize),
        sim_vq=bool(cfg.model.sim_vq),
        forward_mode=QuantizeForwardMode(str(cfg.model.forward_mode)),
        encoder_dropout=float(cfg.model.encoder_dropout),
        encoder_normalize_out=bool(cfg.model.encoder_normalize_out),
    ).to(device)
    model.load_state_dict(state["model_state_dict"])
    model.eval()
    return model, {
        "run_name": str(cfg.get("run_name", run_dir.name)),
        "source_run": str(cfg.source_run),
        "seed": int(cfg.trainer.seed),
        "D": int(cfg.model.n_layers),
        "K_per_level": [int(cfg.model.codebook_size)] * int(cfg.model.n_layers),
        "embed_dim": int(cfg.model.embed_dim),
        "input_dim": int(cfg.model.input_dim),
    }


@torch.no_grad()
def _pack_outputs(
    model: TigerRQVAE, vecs: np.ndarray, batch_size: int, device: torch.device
) -> dict[str, object]:
    n = vecs.shape[0]
    z_in_chunks: list[np.ndarray] = []
    x_hat_chunks: list[np.ndarray] = []
    z_enc_chunks: list[np.ndarray] = []
    z_q_lat_chunks: list[np.ndarray] = []
    codes_chunks: list[np.ndarray] = []
    q_chunks: list[list[np.ndarray]] = []
    r_chunks: list[list[np.ndarray]] = []

    for s in range(0, n, batch_size):
        e = min(s + batch_size, n)
        x = torch.from_numpy(vecs[s:e]).to(device)
        out = model(x, gumbel_t=1.0)
        z_in_chunks.append(x.cpu().numpy())
        x_hat_chunks.append(out.x_hat.cpu().numpy())
        z_enc_chunks.append(out.z_encoded.cpu().numpy())
        z_q_lat_chunks.append(out.z_q_latent.cpu().numpy())
        codes_chunks.append(out.codes.cpu().numpy().astype(np.int64))
        q_chunks.append([q.cpu().numpy() for q in out.quantized_per_level])
        r_chunks.append([r.cpu().numpy() for r in out.residuals_per_level])

    D = len(q_chunks[0])
    D_plus_1 = len(r_chunks[0])
    return {
        "z_input": np.concatenate(z_in_chunks, axis=0),
        "x_hat": np.concatenate(x_hat_chunks, axis=0),
        "z_encoded": np.concatenate(z_enc_chunks, axis=0),
        "z_q_latent": np.concatenate(z_q_lat_chunks, axis=0),
        "codes": np.concatenate(codes_chunks, axis=0),
        "quantized_per_level_latent": [
            np.concatenate([c[d] for c in q_chunks], axis=0) for d in range(D)
        ],
        "residuals_per_level_latent": [
            np.concatenate([c[d] for c in r_chunks], axis=0) for d in range(D_plus_1)
        ],
    }


def _eval_single_run(
    run_dir: Path, device: torch.device, neighbor_ks: list[int], batch_size: int
) -> dict:
    model, meta = _load_model(run_dir, device)
    splits = load_user_splits(meta["source_run"])

    analysis: dict = {
        "run_name": meta["run_name"],
        "kind": "tiger_rqvae",
        "source_run": meta["source_run"],
        "D": meta["D"],
        "K_per_level": meta["K_per_level"],
        "seed": meta["seed"],
        "embed_dim": meta["embed_dim"],
        "input_dim": meta["input_dim"],
        "splits": {},
        "neighbor_ks": list(neighbor_ks),
    }

    for split_name, sp in splits.items():
        vecs = sp.vecs
        logger.info(f"[{run_dir.name}] split={split_name} n={vecs.shape[0]} d={vecs.shape[1]}")
        packed = _pack_outputs(model, vecs, batch_size=batch_size, device=device)

        rec_input = reconstruction_stats(packed["z_input"], packed["x_hat"])
        rec_latent = reconstruction_stats(packed["z_encoded"], packed["z_q_latent"])
        contrib_latent = level_contribution_stats(
            packed["quantized_per_level_latent"],
            packed["residuals_per_level_latent"],
            packed["z_encoded"],
        )
        prefix = prefix_stats(packed["codes"], D=meta["D"])
        coll = code_collision_stats(packed["codes"])

        neigh_input: dict[str, float] = {}
        if split_name in ("val", "test"):
            for k in neighbor_ks:
                if vecs.shape[0] <= k:
                    continue
                neigh_input[f"input_overlap@{k}"] = neighbor_overlap(
                    packed["z_input"], packed["x_hat"], k=k
                )

        analysis["splits"][split_name] = {
            "reconstruction_input": rec_input,
            "reconstruction_latent": rec_latent,
            "level_contributions_latent": contrib_latent,
            "prefix": prefix,
            "collisions": coll,
            "neighbor_overlap_input": neigh_input,
        }

    return analysis


def _discover_runs() -> list[Path]:
    out: list[Path] = []
    for p in sorted(SAVED_DIR.glob("tiger_*")):
        if (p / "model_best.pth").exists():
            out.append(p)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--batch-size", type=int, default=4096)
    ap.add_argument("--neighbor-ks", nargs="*", default=[10, 50])

    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--run", type=str)
    g.add_argument("--runs", nargs="*")
    g.add_argument("--all", action="store_true")

    args = ap.parse_args()
    device = resolve_device(args.device)
    if args.all:
        runs = _discover_runs()
    elif args.runs:
        runs = [SAVED_DIR / r for r in args.runs]
    else:
        runs = [SAVED_DIR / args.run]
    neighbor_ks = [int(k) for k in args.neighbor_ks]

    for run_dir in runs:
        if not run_dir.exists() or not (run_dir / "model_best.pth").exists():
            logger.warning(f"skip (missing): {run_dir}")
            continue
        logger.info(f"=== eval {run_dir.name} ===")
        analysis = _eval_single_run(
            run_dir=run_dir,
            device=device,
            neighbor_ks=neighbor_ks,
            batch_size=args.batch_size,
        )
        out_path = run_dir / "analysis.json"
        save_metrics(out_path, analysis)
        logger.info(f"wrote {out_path}")


if __name__ == "__main__":
    main()
