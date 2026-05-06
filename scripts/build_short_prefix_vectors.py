"""P2 — short-prefix user vectors and HSK codes for true cold-start protocol."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import polars as pl
import torch
from torch.utils.data import DataLoader

from src.data import (
    ITEM_EMBEDDINGS_PARQUET,
    SAVED_DIR,
    USER_VECTORS_DIR,
    load_item_id_map,
    load_user_ids,
)
from src.sasrec import (
    SASRec,
    EvalStateDataset,
    collate_eval,
    load_prefix_sequences,
)
from src.utils.seed import free_device_memory, resolve_device, set_seed

from research.hskmeans.model import HSKMeansQuantizer

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

SHORT_USER_VECTORS_DIR = USER_VECTORS_DIR / "short_prefix"
HSKMEANS_SHORT_CODES_DIR = (
    REPO_ROOT / "research" / "hskmeans" / "artifacts" / "user_codes" / "short_prefix"
)
HSKMEANS_SAVED_ROOT = REPO_ROOT / "research" / "hskmeans" / "saved"

DEFAULT_N_LIST = (1, 5, 10, 25, 50)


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


def _load_sasrec(
    item_source: str,
    n_items: int,
    audio_embeddings: torch.Tensor | None,
    ckpt_path: Path,
    device: torch.device,
) -> SASRec:
    model = SASRec(
        n_items=n_items,
        max_seq_len=200,
        d_model=64,
        n_heads=2,
        n_layers=2,
        item_source=item_source,
        audio_embeddings=audio_embeddings if item_source == "pretrained" else None,
        dim_feedforward=None,
        dropout=0.2,
        layer_norm_eps=1.0e-9,
        init_range=0.02,
    ).to(device)
    state = torch.load(ckpt_path, map_location=device, weights_only=True)
    model.load_state_dict(state["model_state_dict"])
    model.eval()
    return model


def _truncate_first_n(
    full_prefix: dict[int, np.ndarray],
    n: int,
) -> dict[int, np.ndarray]:
    """Cap each sequence to the first ``n`` events by timestamp."""
    out: dict[int, np.ndarray] = {}
    for uid, seq in full_prefix.items():
        if seq.size == 0:
            continue
        out[int(uid)] = seq[:n].astype(np.int64, copy=False)
    return out


@torch.no_grad()
def _infer_vectors(
    model: SASRec,
    short_prefix: dict[int, np.ndarray],
    user_ids: np.ndarray,
    pooling: str,
    batch_size: int,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    """Run SASRec on the short history and return ``(uids, z_u)``."""
    user_ids_set = set(int(u) for u in user_ids.tolist())
    ds = EvalStateDataset(
        prefix_sequences=short_prefix,
        max_seq_len=max(1, max(len(s) for s in short_prefix.values())),
        user_ids_filter=user_ids_set,
    )
    loader = DataLoader(
        ds,
        batch_size=batch_size,
        collate_fn=collate_eval,
        shuffle=False,
        pin_memory=(device.type == "cuda"),
    )
    uid_chunks: list[np.ndarray] = []
    z_chunks: list[np.ndarray] = []
    for batch in loader:
        items = batch["items"].to(device)
        lengths = batch["lengths"].to(device)
        z = model.encode_full_history(items, lengths, pooling=pooling)  # type: ignore[arg-type]
        uid_chunks.append(batch["uids"].numpy())
        z_chunks.append(z.detach().cpu().numpy())
    if not uid_chunks:
        return np.empty(0, dtype=np.int64), np.empty((0, 64), dtype=np.float32)
    uids = np.concatenate(uid_chunks).astype(np.int64)
    vecs = np.concatenate(z_chunks, axis=0).astype(np.float32)
    assert np.all(uids[:-1] < uids[1:]), "uids must be sorted ASC"
    return uids, vecs


def _load_hsk_quantizer(seed: int, branching_tag: str, min_cluster_size: int,
                       device: torch.device) -> HSKMeansQuantizer:
    run = f"hskmeans_B{branching_tag}_m{min_cluster_size}_seed{seed}"
    ckpt = HSKMEANS_SAVED_ROOT / run / "model_best.pth"
    assert ckpt.exists(), f"missing HSK ckpt: {ckpt}"
    state = torch.load(ckpt, map_location=device, weights_only=True)
    branching = [int(b) for b in branching_tag.split("-")]
    nodes_per_level = state.get("nodes_per_level")
    quantizer = HSKMeansQuantizer(
        d=64, branching=branching, nodes_per_level=nodes_per_level
    ).to(device)
    quantizer.load_state_dict(state["model_state_dict"])
    quantizer.eval()
    return quantizer


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42,
                        help="общий seed для SASRec-ID и HSK quantizer")
    parser.add_argument(
        "--content-seed", type=int, default=42,
        help="seed для SASRec-Content (фиксирован, поскольку HSK обучался в "
             "латентном пространстве sasrec_content_seed42_mean)",
    )
    parser.add_argument("--n-list", type=int, nargs="+", default=list(DEFAULT_N_LIST))
    parser.add_argument("--split-set", default="full")
    parser.add_argument("--branching-tag", default="16-8-8")
    parser.add_argument("--min-cluster-size", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--device", default="auto")
    parser.add_argument(
        "--skip-hsk",
        action="store_true",
        help="не строить HSK коды (только z_content/z_id)",
    )
    parser.add_argument(
        "--skip-id",
        action="store_true",
        help="не строить z_id (только z_content + HSK)",
    )
    args = parser.parse_args()

    set_seed(args.seed)
    device = resolve_device(args.device)
    logger.info(f"device: {device}")

    item_map = load_item_id_map()
    n_items = item_map.n_items
    logger.info(f"catalog: n_items={n_items}")

    eval_user_ids: dict[str, np.ndarray] = {}
    full_prefixes: dict[str, dict[int, np.ndarray]] = {}
    for sp in ("val", "test"):
        eval_user_ids[sp] = load_user_ids(args.split_set, sp).cpu().numpy().astype(np.int64)
        full_prefixes[sp] = load_prefix_sequences(args.split_set, sp, item_map)
        eligible = sum(
            1 for uid in eval_user_ids[sp].tolist()
            if uid in full_prefixes[sp] and full_prefixes[sp][uid].size >= 1
        )
        logger.info(
            f"{sp}: n_eval_users={eval_user_ids[sp].shape[0]}, "
            f"users_with_nonempty_prefix={eligible}"
        )

    audio_embeddings = _load_audio_embeddings(item_map)
    content_ckpt = SAVED_DIR / f"sasrec_content_seed{args.content_seed}" / "model_best.pth"
    assert content_ckpt.exists(), f"missing SASRec-Content ckpt: {content_ckpt}"
    content_model = _load_sasrec(
        item_source="pretrained",
        n_items=n_items,
        audio_embeddings=audio_embeddings,
        ckpt_path=content_ckpt,
        device=device,
    )
    logger.info(f"loaded SASRec-Content {content_ckpt}")

    id_model: SASRec | None = None
    if not args.skip_id:
        id_ckpt = SAVED_DIR / f"sasrec_id_seed{args.seed}" / "model_best.pth"
        assert id_ckpt.exists(), f"missing SASRec-ID ckpt: {id_ckpt}"
        id_model = _load_sasrec(
            item_source="trainable",
            n_items=n_items,
            audio_embeddings=None,
            ckpt_path=id_ckpt,
            device=device,
        )
        logger.info(f"loaded SASRec-ID {id_ckpt}")

    hsk_quantizer: HSKMeansQuantizer | None = None
    if not args.skip_hsk:
        hsk_quantizer = _load_hsk_quantizer(
            seed=args.seed,
            branching_tag=args.branching_tag,
            min_cluster_size=args.min_cluster_size,
            device=device,
        )
        logger.info(
            f"loaded HSK quantizer hskmeans_B{args.branching_tag}_m{args.min_cluster_size}"
            f"_seed{args.seed}"
        )

    SHORT_USER_VECTORS_DIR.mkdir(parents=True, exist_ok=True)
    HSKMEANS_SHORT_CODES_DIR.mkdir(parents=True, exist_ok=True)

    for n in args.n_list:
        logger.info(f"=== n={n} ===")
        content_run = f"sasrec_content_seed{args.content_seed}_n{n}"
        id_run = f"sasrec_id_seed{args.seed}_n{n}"
        hsk_run = f"hskmeans_B{args.branching_tag}_m{args.min_cluster_size}_seed{args.seed}_n{n}"

        content_dir = SHORT_USER_VECTORS_DIR / content_run
        id_dir = SHORT_USER_VECTORS_DIR / id_run
        hsk_dir = HSKMEANS_SHORT_CODES_DIR / hsk_run
        content_dir.mkdir(parents=True, exist_ok=True)
        if id_model is not None:
            id_dir.mkdir(parents=True, exist_ok=True)
        if hsk_quantizer is not None:
            hsk_dir.mkdir(parents=True, exist_ok=True)

        for sp in ("val", "test"):
            short_prefix = _truncate_first_n(full_prefixes[sp], n)
            n_users = len(short_prefix)
            mean_len = float(np.mean([s.size for s in short_prefix.values()])) if short_prefix else 0.0
            logger.info(
                f"  {sp}: short_prefix users={n_users}, mean_len={mean_len:.2f}"
            )

            uids_c, z_c = _infer_vectors(
                content_model, short_prefix, eval_user_ids[sp],
                pooling="mean", batch_size=args.batch_size, device=device,
            )
            np.save(content_dir / f"{sp}_user_ids.npy", uids_c)
            np.save(content_dir / f"{sp}_vecs.npy", z_c)
            free_device_memory(device)

            if id_model is not None:
                uids_i, z_i = _infer_vectors(
                    id_model, short_prefix, eval_user_ids[sp],
                    pooling="last", batch_size=args.batch_size, device=device,
                )
                np.save(id_dir / f"{sp}_user_ids.npy", uids_i)
                np.save(id_dir / f"{sp}_vecs.npy", z_i)
                free_device_memory(device)
                assert np.array_equal(uids_c, uids_i), \
                    f"{sp} n={n}: content/id uid mismatch"

            if hsk_quantizer is not None:
                z_t = torch.from_numpy(z_c).to(device)
                codes = hsk_quantizer.encode(z_t).cpu().numpy().astype(np.int64)
                np.save(hsk_dir / f"{sp}_user_ids.npy", uids_c)
                np.save(hsk_dir / f"{sp}_codes.npy", codes)
                free_device_memory(device)

        meta = {
            "n": int(n),
            "seed": int(args.seed),
            "split_set": args.split_set,
            "content_run": content_run,
            "id_run": id_run if id_model is not None else None,
            "hsk_run": hsk_run if hsk_quantizer is not None else None,
            "branching_tag": args.branching_tag,
            "min_cluster_size": args.min_cluster_size,
        }
        with open(content_dir / "extraction.json", "w", encoding="utf-8") as f:
            json.dump({**meta, "pooling": "mean", "source": "sasrec_content"}, f, indent=2)
        if id_model is not None:
            with open(id_dir / "extraction.json", "w", encoding="utf-8") as f:
                json.dump({**meta, "pooling": "last", "source": "sasrec_id"}, f, indent=2)
        if hsk_quantizer is not None:
            with open(hsk_dir / "extraction.json", "w", encoding="utf-8") as f:
                json.dump({**meta, "source": "hskmeans"}, f, indent=2)

    logger.info("DONE.")


if __name__ == "__main__":
    main()
