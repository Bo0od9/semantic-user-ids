"""Diagnostic evaluation of one or more RQ-VAE runs."""

from __future__ import annotations

import argparse
import json
import logging
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402

from src.data import ARTIFACTS_DIR, SAVED_DIR, USER_VECTORS_DIR  # noqa: E402
from src.rqvae import (  # noqa: E402
    RQVAE,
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

USER_CODES_DIR = ARTIFACTS_DIR / "user_codes"
_RUN_PATTERN = re.compile(r"^rqvae_D(\d+)_K([\w-]+)_seed(\d+)$")

DEFAULT_NEIGHBOR_K: list[int] = [10, 50]


def _load_model(run_dir: Path, device: torch.device) -> tuple[RQVAE, dict]:
    """Restore an ``RQVAE`` from ``saved/<run>/`` using config.yaml and model_best.pth."""
    cfg = OmegaConf.load(run_dir / "config.yaml")
    raw_K = cfg.model.K
    if isinstance(raw_K, int):
        ks: list[int] = [int(raw_K)] * int(cfg.model.D)
    else:
        ks = [int(k) for k in raw_K]

    state = torch.load(
        run_dir / "model_best.pth", map_location=device, weights_only=True
    )
    first_cb = state["model_state_dict"]["codebooks.0.codebook"]
    d_input = int(first_cb.shape[1])

    model = RQVAE(
        d=d_input,
        D=int(cfg.model.D),
        K=ks,
        ema_decay=float(cfg.model.ema_decay),
        dead_code_threshold=float(cfg.model.dead_code_threshold),
        init_range=float(cfg.model.init_range),
        laplace_eps=float(cfg.model.laplace_eps),
    ).to(device)
    model.load_state_dict(state["model_state_dict"])
    model.eval()

    meta = {
        "run_name": str(cfg.get("run_name", run_dir.name)),
        "source_run": str(cfg.source_run),
        "D": int(cfg.model.D),
        "K_per_level": ks,
        "seed": int(cfg.trainer.seed),
        "d": d_input,
    }
    return model, meta


def _load_source_vectors(source_run: str) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Return per-split ``(vecs, user_ids)``."""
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


def _eval_single_run(
    run_dir: Path,
    device: torch.device,
    neighbor_ks: list[int],
    batch_size: int,
) -> dict:
    model, meta = _load_model(run_dir, device)
    sources = _load_source_vectors(meta["source_run"])

    analysis: dict = {
        "run_name": meta["run_name"],
        "source_run": meta["source_run"],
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
        neigh = {}
        if split in ("val", "test"):
            for k in neighbor_ks:
                if vecs.shape[0] <= k:
                    logger.warning(
                        f"[{run_dir.name}] split={split}: n={vecs.shape[0]} <= k={k}, skipping"
                    )
                    continue
                ov = neighbor_overlap(packed["z"], packed["z_q"], k=k)
                neigh[f"overlap@{k}"] = ov

        analysis["splits"][split] = {
            "reconstruction": rec,
            "level_contributions": contrib,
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


def _discover_runs() -> list[Path]:
    out: list[Path] = []
    for p in sorted(SAVED_DIR.glob("rqvae_*")):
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
        raise SystemExit("specify --run <name>, --runs ..., or --all")

    neighbor_ks = [int(k) for k in args.neighbor_ks]

    for run_dir in runs:
        if not run_dir.exists():
            logger.warning(f"skip (missing): {run_dir}")
            continue
        if not (run_dir / "model_best.pth").exists():
            logger.warning(f"skip (no model_best.pth): {run_dir}")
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


def _cmd_seed_stability(args: argparse.Namespace) -> None:
    """Family of runs (same D, K, different seeds) into a joint stability table."""
    device = resolve_device(args.device)

    if args.runs:
        run_dirs = [SAVED_DIR / r for r in args.runs]
    else:
        assert args.D is not None and args.K is not None and args.seeds, (
            "seed-stability: укажи --runs или (--D --K --seeds)"
        )
        run_dirs = [
            SAVED_DIR / f"rqvae_D{args.D}_K{args.K}_seed{s}" for s in args.seeds
        ]

    models_meta: list[dict] = []
    loaded: list[tuple[RQVAE, dict]] = []
    for run_dir in run_dirs:
        assert run_dir.exists(), f"run not found: {run_dir}"
        m, meta = _load_model(run_dir, device)
        loaded.append((m, meta))
        models_meta.append(meta)
    src_runs = {meta["source_run"] for meta in models_meta}
    assert len(src_runs) == 1, (
        f"runs come from different source runs: {src_runs}; stability requires a single source"
    )
    source_run = next(iter(src_runs))
    sources = _load_source_vectors(source_run)

    splits_present = list(sources.keys())
    out: dict = {
        "group_runs": [meta["run_name"] for meta in models_meta],
        "seeds": [meta["seed"] for meta in models_meta],
        "D": models_meta[0]["D"],
        "K_per_level": models_meta[0]["K_per_level"],
        "source_run": source_run,
        "splits": {},
    }

    for split in splits_present:
        vecs, uids = sources[split]
        codes_by_seed: dict[int, np.ndarray] = {}
        zq_by_seed: dict[int, np.ndarray] = {}
        for (model, meta) in loaded:
            packed = run_model_on_vectors(
                model, vecs, batch_size=args.batch_size, device=device
            )
            codes_by_seed[meta["seed"]] = packed["codes"]
            zq_by_seed[meta["seed"]] = packed["z_q"]
        stab = seed_stability(
            codes_by_seed=codes_by_seed,
            zq_by_seed=zq_by_seed,
            user_ids_by_seed={s: uids for s in codes_by_seed},
        )
        out["splits"][split] = stab

    out_path = SAVED_DIR / f"seed_stability_D{out['D']}_K{models_meta[0]['K_per_level'][0]}.json"
    if args.out is not None:
        out_path = Path(args.out)
    save_metrics(out_path, out)
    logger.info(f"wrote {out_path}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--batch-size", type=int, default=4096)
    ap.add_argument("--neighbor-ks", nargs="*", default=DEFAULT_NEIGHBOR_K)

    g = ap.add_mutually_exclusive_group(required=False)
    g.add_argument("--run", type=str, help="имя одного рана, напр. rqvae_D4_K256_seed42")
    g.add_argument("--runs", nargs="*", help="несколько ранов")
    g.add_argument("--all", action="store_true", help="все подходящие runs в saved/")

    ap.add_argument(
        "--seed-stability",
        action="store_true",
        help="режим group-stability по нескольким сидам (D, K одинаковы)",
    )
    ap.add_argument("--D", type=int, default=None)
    ap.add_argument("--K", type=str, default=None, help="строковый тег K (1024 или 1024-64-64-64)")
    ap.add_argument("--seeds", nargs="*", type=int, default=None)
    ap.add_argument("--out", type=str, default=None, help="override путь для stability json")

    args = ap.parse_args()
    if args.seed_stability:
        _cmd_seed_stability(args)
    else:
        _cmd_eval(args)


if __name__ == "__main__":
    main()
