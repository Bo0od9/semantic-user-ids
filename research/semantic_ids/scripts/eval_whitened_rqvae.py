"""Diagnostics for whitened RQ-VAE runs."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from research.semantic_ids.whitened_io import LoadedQuantizer, load_quantizer  # noqa: E402
from research.semantic_ids.whitened_model import WhitenedRQVAE  # noqa: E402
from src.data import USER_VECTORS_DIR  # noqa: E402
from src.rqvae.analysis import (  # noqa: E402
    code_collision_stats,
    level_contribution_stats,
    neighbor_overlap,
    prefix_stats,
    reconstruction_stats,
)
from src.utils.io import load_metrics, save_metrics  # noqa: E402
from src.utils.seed import resolve_device  # noqa: E402


logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

RESEARCH_ROOT = REPO_ROOT / "research" / "semantic_ids"
SAVED_DIR = RESEARCH_ROOT / "saved"


def _load_source_vectors(source_run: str) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    src_dir = USER_VECTORS_DIR / source_run
    assert src_dir.exists(), f"source vectors not found: {src_dir}"
    out: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for split in ("train", "val", "test"):
        vp = src_dir / f"{split}_vecs.npy"
        up = src_dir / f"{split}_user_ids.npy"
        if not vp.exists():
            continue
        vecs = np.load(vp).astype(np.float32, copy=False)
        uids = np.load(up).astype(np.int64, copy=False)
        out[split] = (vecs, uids)
    return out


@torch.no_grad()
def _pack_outputs(
    model: WhitenedRQVAE, vecs: np.ndarray, batch_size: int, device: torch.device
) -> dict[str, object]:
    """Run the model on vecs; collect everything needed for analysis."""
    n = vecs.shape[0]
    z_chunks: list[np.ndarray] = []
    zq_in_chunks: list[np.ndarray] = []
    codes_chunks: list[np.ndarray] = []
    q_w_chunks: list[list[np.ndarray]] = []
    r_w_chunks: list[list[np.ndarray]] = []
    q_in_chunks: list[list[np.ndarray]] = []
    r_in_chunks: list[list[np.ndarray]] = []

    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        z_in = torch.from_numpy(vecs[start:end]).to(device)
        out = model(z_in)
        zq_input = model.reconstruct_input_space(out["codes"])

        z_chunks.append(z_in.cpu().numpy())
        zq_in_chunks.append(zq_input.cpu().numpy())
        codes_chunks.append(out["codes"].cpu().numpy().astype(np.int64))

        q_w = [q.cpu().numpy() for q in out["quantized_per_level"]]
        r_w = [r.cpu().numpy() for r in out["residuals_per_level"]]
        q_w_chunks.append(q_w)
        r_w_chunks.append(r_w)

        q_in = [model.unwhiten_delta(q).cpu().numpy() for q in out["quantized_per_level"]]
        z_np = z_in.cpu().numpy()
        mean_np = model.mean_buf.detach().cpu().numpy().astype(np.float32)
        cumulative = np.broadcast_to(mean_np, z_np.shape).copy()
        r_in = [z_np]
        for q_d in q_in:
            cumulative = cumulative + q_d
            r_in.append(z_np - cumulative)
        q_in_chunks.append(q_in)
        r_in_chunks.append(r_in)

    z_all = np.concatenate(z_chunks, axis=0)
    zq_in_all = np.concatenate(zq_in_chunks, axis=0)
    codes_all = np.concatenate(codes_chunks, axis=0)
    D = len(q_w_chunks[0])
    D_plus_1 = len(r_w_chunks[0])
    q_w_all = [np.concatenate([c[d] for c in q_w_chunks], axis=0) for d in range(D)]
    r_w_all = [np.concatenate([c[d] for c in r_w_chunks], axis=0) for d in range(D_plus_1)]
    q_in_all = [np.concatenate([c[d] for c in q_in_chunks], axis=0) for d in range(D)]
    r_in_all = [np.concatenate([c[d] for c in r_in_chunks], axis=0) for d in range(D_plus_1)]

    return {
        "z_input": z_all,
        "z_q_input": zq_in_all,
        "codes": codes_all,
        "quantized_per_level_whitened": q_w_all,
        "residuals_per_level_whitened": r_w_all,
        "quantized_per_level_input": q_in_all,
        "residuals_per_level_input": r_in_all,
    }


def _eval_single_run(
    run_dir: Path, device: torch.device, neighbor_ks: list[int], batch_size: int
) -> dict:
    loaded: LoadedQuantizer = load_quantizer(run_dir, device=device)
    assert loaded.kind == "whitened", f"{run_dir.name} is kind={loaded.kind}; use scripts/eval_rqvae_run.py"
    model = loaded.model
    assert isinstance(model, WhitenedRQVAE)

    sources = _load_source_vectors(loaded.meta["source_run"])

    analysis: dict = {
        "run_name": loaded.meta["run_name"],
        "source_run": loaded.meta["source_run"],
        "D": loaded.D,
        "K_per_level": loaded.Ks,
        "seed": loaded.meta["seed"],
        "d": loaded.d,
        "kind": "whitened_rqvae",
        "whitening_mode": loaded.meta.get("whitening_mode"),
        "splits": {},
        "neighbor_ks": list(neighbor_ks),
    }

    for split, (vecs, _uids) in sources.items():
        logger.info(
            f"[{run_dir.name}] split={split} n={vecs.shape[0]} d={vecs.shape[1]}"
        )
        packed = _pack_outputs(model, vecs, batch_size=batch_size, device=device)

        rec = reconstruction_stats(packed["z_input"], packed["z_q_input"])
        contrib_w = level_contribution_stats(
            packed["quantized_per_level_whitened"],
            packed["residuals_per_level_whitened"],
            packed["residuals_per_level_whitened"][0],
        )
        contrib_in = level_contribution_stats(
            packed["quantized_per_level_input"],
            packed["residuals_per_level_input"],
            packed["z_input"],
        )
        prefix = prefix_stats(packed["codes"], D=loaded.D)
        coll = code_collision_stats(packed["codes"])
        neigh = {}
        if split in ("val", "test"):
            for k in neighbor_ks:
                if vecs.shape[0] <= k:
                    continue
                ov = neighbor_overlap(packed["z_input"], packed["z_q_input"], k=k)
                neigh[f"overlap@{k}"] = ov

        analysis["splits"][split] = {
            "reconstruction": rec,
            "level_contributions_whitened": contrib_w,
            "level_contributions_input": contrib_in,
            "prefix": prefix,
            "collisions": coll,
            "neighbor_overlap": neigh,
        }

    train_resets: dict = {"n_resets_total": None, "n_resets_per_level": None}
    mpath = run_dir / "metrics.json"
    if mpath.exists():
        mj = load_metrics(mpath)
        if "n_resets_total" in mj:
            train_resets["n_resets_total"] = int(mj["n_resets_total"])
        if "n_resets_per_level" in mj:
            train_resets["n_resets_per_level"] = list(mj["n_resets_per_level"])
    analysis["train_resets"] = train_resets

    return analysis


def _discover_whitened_runs() -> list[Path]:
    out: list[Path] = []
    for pattern in ("rqvae_white_*", "rqvae_whitepca_*"):
        for p in sorted(SAVED_DIR.glob(pattern)):
            if not p.is_dir():
                continue
            if not (p / "model_best.pth").exists():
                continue
            out.append(p)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--batch-size", type=int, default=4096)
    ap.add_argument("--neighbor-ks", nargs="*", type=int, default=[10, 50])
    g = ap.add_mutually_exclusive_group(required=False)
    g.add_argument("--run", type=str)
    g.add_argument("--runs", nargs="*")
    g.add_argument("--all", action="store_true")
    args = ap.parse_args()

    device = resolve_device(args.device)
    logger.info(f"device={device}")

    if args.all:
        runs = _discover_whitened_runs()
    elif args.runs:
        runs = [SAVED_DIR / r for r in args.runs]
    elif args.run:
        runs = [SAVED_DIR / args.run]
    else:
        raise SystemExit("specify --run, --runs, or --all")

    for run_dir in runs:
        if not run_dir.exists():
            logger.warning(f"skip missing: {run_dir}")
            continue
        logger.info(f"=== eval {run_dir.name} ===")
        analysis = _eval_single_run(run_dir, device, args.neighbor_ks, args.batch_size)
        save_metrics(run_dir / "analysis.json", analysis)
        logger.info(f"wrote {run_dir / 'analysis.json'}")


if __name__ == "__main__":
    main()
