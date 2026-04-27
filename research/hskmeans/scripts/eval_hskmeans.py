"""Evaluate saved hierarchical spherical k-means runs."""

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

from research.hskmeans.analysis import prefix_neighbor_capture  # noqa: E402
from research.hskmeans.model import HSKMeansQuantizer  # noqa: E402
from src.data import USER_VECTORS_DIR  # noqa: E402
from src.rqvae.analysis import (  # noqa: E402
    code_collision_stats,
    level_contribution_stats,
    neighbor_overlap,
    prefix_stats,
    reconstruction_stats,
    run_model_on_vectors,
    seed_stability,
)
from src.utils.io import save_metrics  # noqa: E402
from src.utils.seed import resolve_device  # noqa: E402


logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

RESEARCH_ROOT = REPO_ROOT / "research" / "hskmeans"
SAVED_DIR = RESEARCH_ROOT / "saved"


def load_model(run_dir: Path, device: torch.device) -> tuple[HSKMeansQuantizer, dict]:
    cfg = OmegaConf.load(run_dir / "config.yaml")
    state = torch.load(run_dir / "model_best.pth", map_location=device, weights_only=True)
    model = HSKMeansQuantizer(
        d=int(state["d"]),
        branching=[int(k) for k in state["branching"]],
        nodes_per_level=[int(n) for n in state["nodes_per_level"]],
    ).to(device)
    model.load_state_dict(state["model_state_dict"])
    model.mark_fitted()
    model.eval()
    meta = {
        "run_name": str(cfg.get("run_name", run_dir.name)),
        "source_run": str(state.get("source_run", cfg.source_run)),
        "D": int(state["D"]),
        "branching": [int(k) for k in state["branching"]],
        "branching_tag": str(state.get("branching_tag", "-".join(str(k) for k in state["branching"]))),
        "nodes_per_level": [int(n) for n in state["nodes_per_level"]],
        "code_vocab_size": int(state["code_vocab_size"]),
        "min_cluster_size": int(state["min_cluster_size"]),
        "seed": int(state["seed"]),
        "d": int(state["d"]),
    }
    return model, meta


def _load_source(source_run: str) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    src = USER_VECTORS_DIR / source_run
    assert src.exists(), f"missing source vectors: {src}"
    out: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for split in ("train", "val", "test"):
        vp = src / f"{split}_vecs.npy"
        up = src / f"{split}_user_ids.npy"
        if vp.exists():
            out[split] = (
                np.load(vp).astype(np.float32, copy=False),
                np.load(up).astype(np.int64, copy=False),
            )
    return out


def eval_one(
    run_dir: Path,
    device: torch.device,
    batch_size: int,
    neighbor_ks: list[int],
) -> dict:
    model, meta = load_model(run_dir, device)
    sources = _load_source(meta["source_run"])
    analysis: dict = {
        "run_name": meta["run_name"],
        "tokenizer": "hskmeans",
        "source_run": meta["source_run"],
        "D": meta["D"],
        "branching": meta["branching"],
        "branching_tag": meta["branching_tag"],
        "nodes_per_level": meta["nodes_per_level"],
        "code_vocab_size": meta["code_vocab_size"],
        "min_cluster_size": meta["min_cluster_size"],
        "seed": meta["seed"],
        "d": meta["d"],
        "neighbor_ks": neighbor_ks,
        "splits": {},
    }

    for split, (vecs, _uids) in sources.items():
        logger.info("[%s] split=%s n=%d", run_dir.name, split, vecs.shape[0])
        packed = run_model_on_vectors(model, vecs, batch_size=batch_size, device=device)
        neigh: dict[str, float] = {}
        capture = []
        if split in ("val", "test"):
            for k in neighbor_ks:
                if vecs.shape[0] > k:
                    neigh[f"overlap@{k}"] = neighbor_overlap(packed["z"], packed["z_q"], k=k)
            capture = prefix_neighbor_capture(
                packed["z"],
                packed["codes"],
                neighbor_ks=[k for k in neighbor_ks if vecs.shape[0] > k],
            )
        analysis["splits"][split] = {
            "reconstruction": reconstruction_stats(packed["z"], packed["z_q"]),
            "level_contributions": level_contribution_stats(
                packed["quantized_per_level"],
                packed["residuals_per_level"],
                packed["z"],
            ),
            "prefix": prefix_stats(packed["codes"], D=meta["D"]),
            "collisions": code_collision_stats(packed["codes"]),
            "neighbor_overlap": neigh,
            "prefix_neighbor_capture": capture,
        }
    return analysis


def cmd_eval(args: argparse.Namespace) -> None:
    device = resolve_device(args.device)
    runs = [SAVED_DIR / args.run] if args.run else [SAVED_DIR / r for r in args.runs]
    neighbor_ks = [int(k) for k in args.neighbor_ks]
    for run_dir in runs:
        analysis = eval_one(run_dir, device, int(args.batch_size), neighbor_ks)
        save_metrics(run_dir / "analysis.json", analysis)
        logger.info("wrote %s", run_dir / "analysis.json")


def cmd_seed_stability(args: argparse.Namespace) -> None:
    device = resolve_device(args.device)
    run_dirs = [SAVED_DIR / r for r in args.runs]
    loaded = [load_model(run_dir, device) for run_dir in run_dirs]
    srcs = {meta["source_run"] for _, meta in loaded}
    assert len(srcs) == 1, f"different source runs: {srcs}"
    sources = _load_source(next(iter(srcs)))
    out = {
        "group_runs": [meta["run_name"] for _, meta in loaded],
        "seeds": [meta["seed"] for _, meta in loaded],
        "tokenizer": "hskmeans",
        "branching": loaded[0][1]["branching"],
        "nodes_per_level": [meta["nodes_per_level"] for _, meta in loaded],
        "splits": {},
    }
    for split, (vecs, uids) in sources.items():
        codes_by_seed: dict[int, np.ndarray] = {}
        zq_by_seed: dict[int, np.ndarray] = {}
        for model, meta in loaded:
            packed = run_model_on_vectors(model, vecs, batch_size=args.batch_size, device=device)
            codes_by_seed[meta["seed"]] = packed["codes"]
            zq_by_seed[meta["seed"]] = packed["z_q"]
        out["splits"][split] = seed_stability(
            codes_by_seed=codes_by_seed,
            zq_by_seed=zq_by_seed,
            user_ids_by_seed={s: uids for s in codes_by_seed},
        )
    out_path = Path(args.out) if args.out else SAVED_DIR / "seed_stability_hskmeans.json"
    save_metrics(out_path, out)
    logger.info("wrote %s", out_path)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    ev = sub.add_parser("eval")
    ev.add_argument("--run")
    ev.add_argument("--runs", nargs="*")
    ev.add_argument("--device", default="auto")
    ev.add_argument("--batch-size", type=int, default=4096)
    ev.add_argument("--neighbor-ks", nargs="*", default=[10, 50])
    ev.set_defaults(func=cmd_eval)

    st = sub.add_parser("seed-stability")
    st.add_argument("--runs", nargs="+", required=True)
    st.add_argument("--out", default=None)
    st.add_argument("--device", default="auto")
    st.add_argument("--batch-size", type=int, default=4096)
    st.set_defaults(func=cmd_seed_stability)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
