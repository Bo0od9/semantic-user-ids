"""Re-extract user vectors from a trained SASRec checkpoint without retraining."""

from __future__ import annotations

import logging
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import hydra  # noqa: E402
import numpy as np  # noqa: E402
import polars as pl  # noqa: E402
import torch  # noqa: E402
from omegaconf import DictConfig, OmegaConf  # noqa: E402

from src.data import (  # noqa: E402
    ITEM_EMBEDDINGS_PARQUET,
    SAVED_DIR,
    USER_VECTORS_DIR,
    load_item_id_map,
)
from src.sasrec import SASRec, extract_and_save  # noqa: E402
from src.utils.seed import resolve_device, set_seed  # noqa: E402


logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


def _load_audio_embeddings(item_id_map) -> torch.Tensor:
    df = (
        pl.scan_parquet(ITEM_EMBEDDINGS_PARQUET)
        .select("item_id", "normalized_embed")
        .collect()
    )
    raw_ids = df["item_id"].to_numpy().astype(np.int64)
    embeds_list = df["normalized_embed"].to_list()
    embeds = torch.tensor(np.asarray(embeds_list, dtype=np.float32))
    dense = item_id_map.to_dense(raw_ids)
    aligned = torch.zeros(item_id_map.n_items, embeds.shape[1], dtype=torch.float32)
    aligned[dense] = embeds
    return aligned


@hydra.main(version_base=None, config_path="../configs")
def main(cfg: DictConfig) -> None:
    pooling = str(OmegaConf.select(cfg, "pooling", default="last"))
    if pooling not in ("last", "mean"):
        raise ValueError(f"pooling must be 'last' or 'mean', got {pooling!r}")
    out_suffix = str(OmegaConf.select(cfg, "out_suffix", default=""))

    cudnn_det = bool(OmegaConf.select(cfg, "trainer.cudnn_deterministic", default=True))
    set_seed(cfg.trainer.seed, cudnn_deterministic=cudnn_det)
    device = resolve_device(cfg.trainer.device)

    item_map = load_item_id_map()
    audio_embeddings = (
        _load_audio_embeddings(item_map) if cfg.item_source == "pretrained" else None
    )

    model = SASRec(
        n_items=item_map.n_items,
        max_seq_len=cfg.model.max_seq_len,
        d_model=cfg.model.d_model,
        n_heads=cfg.model.n_heads,
        n_layers=cfg.model.n_layers,
        item_source=cfg.item_source,
        audio_embeddings=audio_embeddings,
        dim_feedforward=cfg.model.dim_feedforward,
        dropout=cfg.model.dropout,
        layer_norm_eps=cfg.model.layer_norm_eps,
        init_range=cfg.model.init_range,
    ).to(device)

    ckpt_path = SAVED_DIR / cfg.run_name / "model_best.pth"
    assert ckpt_path.exists(), f"checkpoint not found: {ckpt_path}"
    state = torch.load(ckpt_path, map_location=device, weights_only=True)
    model.load_state_dict(state["model_state_dict"])
    logger.info(
        f"loaded checkpoint {ckpt_path} (best_step={state.get('best_step')}, "
        f"best_metric={state.get('best_metric')})"
    )

    out_dir = USER_VECTORS_DIR / f"{cfg.run_name}{out_suffix}"
    logger.info(f"extracting pooling={pooling} → {out_dir}")
    extract_and_save(
        model=model,
        item_id_map=item_map,
        split_set=cfg.data.split_set,
        out_dir=out_dir,
        max_seq_len=cfg.model.max_seq_len,
        batch_size=cfg.trainer.eval_batch_size,
        device=device,
        pooling=pooling,
    )

    (out_dir / "extraction.json").write_text(
        f'{{"pooling": "{pooling}", "source_run": "{cfg.run_name}"}}\n',
        encoding="utf-8",
    )
    logger.info(f"DONE. vectors_dir={out_dir}")


if __name__ == "__main__":
    main()
