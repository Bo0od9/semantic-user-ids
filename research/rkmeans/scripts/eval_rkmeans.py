"""Diagnostics for RK-Means runs."""

from __future__ import annotations

import argparse
import logging
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402

from research.rkmeans.model import RKMeansQuantizer  # noqa: E402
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
from src.utils.io import load_metrics, save_metrics  # noqa: E402
from src.utils.seed import resolve_device  # noqa: E402


logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

RESEARCH_ROOT = REPO_ROOT / "research" / "rkmeans"
SAVED_DIR = RESEARCH_ROOT / "saved"

_RUN_PATTERN = re.compile(r"^(rkmeans_decorr|rkmeans)_D(\d+)_K([\w-]+)_seed(\d+)$")
DEFAULT_NEIGHBOR_K: list[int] = [10, 50]


def _load_model(run_dir: Path, device: torch.device) -> tuple[RKMeansQuantizer, dict]:
    cfg = OmegaConf.load(run_dir / "config.yaml")
    state = torch.load(run_dir / "model_best.pth", map_location=device, weights_only=True)
    D = int(state["D"])
    ks = [int(k) for k in state["K_per_level"]]
    decorr = bool(state["decorrelate"])
    d = int(state["d"])

    model = RKMeansQuantizer(d=d, D=D, K=ks, decorrelate=decorr).to(device)
    model.load_state_dict(state["model_state_dict"])
    model.mark_fitted()
    model.eval()

    meta = {
        "run_name": str(cfg.get("run_name", run_dir.name)),
        "source_run": str(cfg.source_run),
        "D": D,
        "K_per_level": ks,
        "decorrelate": decorr,
        "seed": int(cfg.trainer.seed),
        "d": d,
    }
    return model, meta


def _load_source(source_run: str) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    src = USER_VECTORS_DIR / source_run
    assert src.exists(), f"missing source vectors: {src}"
    out: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for split in ("train", "val", "test"):
        vp = src / f"{split}_vecs.npy"
        up = src / f"{split}_user_ids.npy"
        if not vp.exists():
            continue
        vecs = np.load(vp).astype(np.float32, copy=False)
        uids = np.load(up).astype(np.int64, copy=False)
        out[split] = (vecs, uids)
    return out


def _eval_one_run(
    run_dir: Path,
    device: torch.device,
    neighbor_ks: list[int],
    batch_size: int,
) -> dict:
    model, meta = _load_model(run_dir, device)
    sources = _load_source(meta["source_run"])

    analysis: dict = {
        "run_name": meta["run_name"],
        "source_run": meta["source_run"],
        "tokenizer": "rkmeans_decorr" if meta["decorrelate"] else "rkmeans",
        "D": meta["D"],
        "K_per_level": meta["K_per_level"],
        "seed": meta["seed"],
        "d": meta["d"],
        "splits": {},
        "neighbor_ks": list(neighbor_ks),
    }

    for split, (vecs, _uids) in sources.items():
        logger.info(
            f"[{run_dir.name}] split={split} n={vecs.shape[0]} d={vecs.shape[1]}"
        )
        packed = run_model_on_vectors(model, vecs, batch_size=batch_size, device=device)
        rec = reconstruction_stats(packed["z"], packed["z_q"])
        contrib = level_contribution_stats(
            packed["quantized_per_level"],
            packed["residuals_per_level"],
            packed["z"],
        )
        prefix = prefix_stats(packed["codes"], D=meta["D"])
        coll = code_collision_stats(packed["codes"])
        neigh: dict = {}
        if split in ("val", "test"):
            for k in neighbor_ks:
                if vecs.shape[0] <= k:
                    continue
                neigh[f"overlap@{k}"] = neighbor_overlap(packed["z"], packed["z_q"], k=k)
        analysis["splits"][split] = {
            "reconstruction": rec,
            "level_contributions": contrib,
            "prefix": prefix,
            "collisions": coll,
            "neighbor_overlap": neigh,
        }

    mpath = run_dir / "metrics.json"
    if mpath.exists():
        m = load_metrics(mpath)
        analysis["per_level_utilization_train"] = m.get("per_level_utilization_train")
        analysis["final_recon_mse_train"] = m.get("final_recon_mse_train")

    return analysis


def _discover_runs() -> list[Path]:
    out: list[Path] = []
    for p in sorted(SAVED_DIR.glob("rkmeans*_seed*")):
        if _RUN_PATTERN.match(p.name) and (p / "model_best.pth").exists():
            out.append(p)
    return out


def _cmd_eval(args: argparse.Namespace) -> None:
    device = resolve_device(args.device)
    logger.info(f"device={device}")
    if args.all:
        runs = _discover_runs()
    elif args.runs:
        runs = [SAVED_DIR / r for r in args.runs]
    elif args.run:
        runs = [SAVED_DIR / args.run]
    else:
        raise SystemExit("укажи --run, --runs или --all")

    neighbor_ks = [int(k) for k in args.neighbor_ks]
    for run_dir in runs:
        if not (run_dir / "model_best.pth").exists():
            logger.warning(f"skip (no model_best.pth): {run_dir}")
            continue
        logger.info(f"=== eval {run_dir.name} ===")
        analysis = _eval_one_run(
            run_dir=run_dir,
            device=device,
            neighbor_ks=neighbor_ks,
            batch_size=args.batch_size,
        )
        save_metrics(run_dir / "analysis.json", analysis)
        logger.info(f"wrote {run_dir / 'analysis.json'}")


def _cmd_seed_stability(args: argparse.Namespace) -> None:
    device = resolve_device(args.device)
    if args.runs:
        run_dirs = [SAVED_DIR / r for r in args.runs]
    else:
        assert args.D is not None and args.K is not None and args.seeds, (
            "укажи --runs или (--D --K --seeds [--decorr])"
        )
        prefix = "rkmeans_decorr" if args.decorr else "rkmeans"
        run_dirs = [SAVED_DIR / f"{prefix}_D{args.D}_K{args.K}_seed{s}" for s in args.seeds]

    loaded: list[tuple[RKMeansQuantizer, dict]] = []
    for run_dir in run_dirs:
        assert run_dir.exists(), f"missing run: {run_dir}"
        loaded.append(_load_model(run_dir, device))

    srcs = {meta["source_run"] for _, meta in loaded}
    assert len(srcs) == 1, f"different source runs across seeds: {srcs}"
    decorrs = {meta["decorrelate"] for _, meta in loaded}
    assert len(decorrs) == 1, f"mixed plain/decorr in one group: {decorrs}"
    source_run = next(iter(srcs))
    sources = _load_source(source_run)

    out: dict = {
        "group_runs": [meta["run_name"] for _, meta in loaded],
        "seeds": [meta["seed"] for _, meta in loaded],
        "tokenizer": "rkmeans_decorr" if next(iter(decorrs)) else "rkmeans",
        "D": loaded[0][1]["D"],
        "K_per_level": loaded[0][1]["K_per_level"],
        "source_run": source_run,
        "splits": {},
    }

    for split, (vecs, uids) in sources.items():
        codes_by_seed: dict[int, np.ndarray] = {}
        zq_by_seed: dict[int, np.ndarray] = {}
        for model, meta in loaded:
            packed = run_model_on_vectors(model, vecs, batch_size=args.batch_size, device=device)
            codes_by_seed[meta["seed"]] = packed["codes"]
            zq_by_seed[meta["seed"]] = packed["z_q"]
        stab = seed_stability(
            codes_by_seed=codes_by_seed,
            zq_by_seed=zq_by_seed,
            user_ids_by_seed={s: uids for s in codes_by_seed},
        )
        out["splits"][split] = stab

    k_tag = "-".join(str(k) for k in out["K_per_level"]) if len(set(out["K_per_level"])) > 1 else str(out["K_per_level"][0])
    mode_tag = "decorr" if next(iter(decorrs)) else "plain"
    default_out = SAVED_DIR / f"seed_stability_{mode_tag}_D{out['D']}_K{k_tag}.json"
    out_path = Path(args.out) if args.out else default_out
    save_metrics(out_path, out)
    logger.info(f"wrote {out_path}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--batch-size", type=int, default=4096)
    ap.add_argument("--neighbor-ks", nargs="*", default=DEFAULT_NEIGHBOR_K)

    g = ap.add_mutually_exclusive_group(required=False)
    g.add_argument("--run", type=str)
    g.add_argument("--runs", nargs="*")
    g.add_argument("--all", action="store_true")

    ap.add_argument("--seed-stability", action="store_true")
    ap.add_argument("--D", type=int, default=None)
    ap.add_argument("--K", type=str, default=None)
    ap.add_argument("--seeds", nargs="*", type=int, default=None)
    ap.add_argument("--decorr", action="store_true", help="для seed-stability — искать rkmeans_decorr_* раны")
    ap.add_argument("--out", type=str, default=None)

    args = ap.parse_args()
    if args.seed_stability:
        _cmd_seed_stability(args)
    else:
        _cmd_eval(args)


if __name__ == "__main__":
    main()
