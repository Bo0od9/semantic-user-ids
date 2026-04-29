"""Extract user codes from a trained TIGER model for every split."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))

import torch  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402

from research.tiger.dataset import load_user_splits  # noqa: E402
from research.tiger.extract import (  # noqa: E402
    append_dedup_token,
    extract_codes_for_users,
    package_codes_no_dedup,
    save_extracted_codes,
)
from research.tiger.quantize import QuantizeForwardMode  # noqa: E402
from research.tiger.tiger_rqvae import TigerRQVAE  # noqa: E402
from src.data import ARTIFACTS_DIR  # noqa: E402
from src.utils.seed import resolve_device  # noqa: E402


logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


TIGER_ROOT = REPO_ROOT / "research" / "tiger"
SAVED_DIR = TIGER_ROOT / "saved"
USER_CODES_DIR = ARTIFACTS_DIR / "user_codes"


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
        "default_with_dedup": bool(OmegaConf.select(cfg, "extract.with_dedup", default=False)),
        "default_max_dedup": int(OmegaConf.select(cfg, "extract.max_dedup", default=1024)),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", required=True, help="имя рана в research/tiger/saved/")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--batch-size", type=int, default=4096)
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--with-dedup", action="store_true", help="форсировать dedup token")
    g.add_argument("--no-dedup", action="store_true", help="форсировать БЕЗ dedup token")
    ap.add_argument("--max-dedup", type=int, default=None)
    args = ap.parse_args()

    device = resolve_device(args.device)
    run_dir = SAVED_DIR / args.run
    assert run_dir.exists(), f"run not found: {run_dir}"
    model, meta = _load_model(run_dir, device)

    if args.with_dedup:
        with_dedup = True
    elif args.no_dedup:
        with_dedup = False
    else:
        with_dedup = meta["default_with_dedup"]
    max_dedup = args.max_dedup if args.max_dedup is not None else meta["default_max_dedup"]
    logger.info(f"with_dedup={with_dedup} max_dedup={max_dedup}")

    splits = load_user_splits(meta["source_run"])
    by_split = {}
    for split_name, sp in splits.items():
        codes = extract_codes_for_users(
            model=model, vecs=sp.vecs, batch_size=args.batch_size, device=device
        )
        if with_dedup:
            ec = append_dedup_token(codes, sp.user_ids, max_dedup=max_dedup)
        else:
            ec = package_codes_no_dedup(codes, sp.user_ids)
        by_split[split_name] = ec
        logger.info(
            f"[{split_name}] n={ec.codes.shape[0]} levels={ec.codes.shape[1]} "
            f"unique_full={ec.n_unique_full_codes} collisions={ec.n_collisions} "
            f"max_dedup_used={ec.max_dedup_used}"
        )

    out_dir = USER_CODES_DIR / args.run
    save_extracted_codes(
        out_dir,
        by_split,
        run_meta={
            "rqvae_run": args.run,
            "source_run": meta["source_run"],
            "seed": meta["seed"],
            "kind": "tiger_rqvae",
        },
    )
    logger.info(f"DONE. wrote {out_dir}")


if __name__ == "__main__":
    main()
