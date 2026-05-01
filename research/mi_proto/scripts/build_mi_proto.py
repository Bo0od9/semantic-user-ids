"""Build MI-PROTO-RQ codes for train/val/test and save artefacts."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))

import polars as pl  # noqa: E402

from research.mi_proto.model import MIProtoConfig, MIProtoQuantizer, l2_normalize  # noqa: E402
from research.mi_proto.trainer import fit_mi_proto  # noqa: E402
from research.mi_proto.extract import (  # noqa: E402
    build_user_interests,
    encode_users,
    primary_codes,
    save_multi_interest_parquet,
)
from src.data import (  # noqa: E402
    ARTIFACTS_DIR,
    ITEM_EMBEDDINGS_PARQUET,
    USER_VECTORS_DIR,
    load_item_id_map,
)
from src.sasrec.dataset import load_prefix_sequences, load_user_sequences, load_temporal_cutoffs  # noqa: E402
from src.data.paths import resolve_split_parquet  # noqa: E402


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def load_item_audio_embeddings(item_id_map) -> np.ndarray:
    """Return dense-indexed (n_items, 128) L2-normed audio embeddings."""
    lf = pl.scan_parquet(ITEM_EMBEDDINGS_PARQUET).select("item_id", "normalized_embed")
    df = lf.collect()
    raw_ids = df["item_id"].to_numpy()
    dense_ids = item_id_map.to_dense(raw_ids)
    mask = dense_ids >= 0
    raw_ids = raw_ids[mask]
    dense_ids = dense_ids[mask]
    vecs = np.vstack(df["normalized_embed"].to_list()).astype(np.float32)[mask]
    n_items = int(item_id_map.n_items)
    out = np.zeros((n_items, vecs.shape[1]), dtype=np.float32)
    out[dense_ids] = vecs
    return l2_normalize(out)


def _train_item_mask(train_sequences: dict[int, np.ndarray], n_items: int) -> np.ndarray:
    mask = np.zeros(n_items, dtype=bool)
    for items in train_sequences.values():
        if items.size:
            mask[items] = True
    return mask


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--G", type=int, default=128)
    parser.add_argument("--K-int", type=int, default=3)
    parser.add_argument("--D", type=int, default=3)
    parser.add_argument("--K", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--split-set", default="full")
    parser.add_argument(
        "--source-run",
        default="sasrec_content_seed42_mean",
        help="User id listings to align with. Controls which users receive codes.",
    )
    parser.add_argument("--out-name", default=None)
    args = parser.parse_args()

    cfg = MIProtoConfig(
        G=args.G, K_int=args.K_int, D=args.D, K=args.K, seed=args.seed
    )
    out_name = args.out_name or f"mi_proto_G{cfg.G}_Kint{cfg.K_int}_D{cfg.D}_K{cfg.K}_seed{cfg.seed}"
    out_dir = Path(__file__).resolve().parent.parent / "artifacts" / out_name
    out_dir.mkdir(parents=True, exist_ok=True)

    log(f"out dir: {out_dir}")
    log("Loading item id map + audio embeddings")
    item_id_map = load_item_id_map()
    item_emb = load_item_audio_embeddings(item_id_map)
    log(f"item_emb: {item_emb.shape}")

    log("Loading train/val/test user id listings from source-run artefacts")
    src = USER_VECTORS_DIR / args.source_run
    train_uids = np.load(src / "train_user_ids.npy").astype(np.int64)
    val_uids = np.load(src / "val_user_ids.npy").astype(np.int64)
    test_uids = np.load(src / "test_user_ids.npy").astype(np.int64)
    log(f"users train={len(train_uids)} val={len(val_uids)} test={len(test_uids)}")

    log("Loading A2 prefix sequences (train < T_val; val < T_val; test < T_test)")
    cutoffs = load_temporal_cutoffs()
    train_seq = load_user_sequences(
        [resolve_split_parquet(args.split_set, "train")], item_id_map
    )
    train_seq = {uid: train_seq[int(uid)] for uid in train_uids if int(uid) in train_seq}
    val_seq = train_seq
    val_prefix = {uid: val_seq[int(uid)] for uid in val_uids if int(uid) in val_seq}
    test_prefix = load_prefix_sequences(args.split_set, "test", item_id_map)
    test_prefix = {uid: test_prefix[int(uid)] for uid in test_uids if int(uid) in test_prefix}

    log("Fitting MI-PROTO-RQ on train")
    active_mask = _train_item_mask(train_seq, item_emb.shape[0])
    model, result = fit_mi_proto(
        cfg,
        item_emb=item_emb,
        item_used_in_train=active_mask,
        train_sequences=train_seq,
        train_user_ids=train_uids,
    )
    item_protos: np.ndarray = getattr(model, "_item_prototypes")

    def _encode_split(name: str, sequences: dict[int, np.ndarray], uids: np.ndarray) -> dict[str, np.ndarray]:
        log(f"Encoding {name}: {len(uids)} users")
        z_int, mass, proto_ids, valid = build_user_interests(
            model, sequences, uids, item_protos, item_emb
        )
        codes = encode_users(model, z_int, valid)
        pcodes = primary_codes(codes, mass)
        np.save(out_dir / f"{name}_codes_primary.npy", pcodes)
        np.save(out_dir / f"{name}_codes_multi.npy", codes)
        np.save(out_dir / f"{name}_interest_mass.npy", mass)
        np.save(out_dir / f"{name}_interest_proto.npy", proto_ids)
        np.save(out_dir / f"{name}_valid.npy", valid)
        np.save(out_dir / f"{name}_user_ids.npy", uids)
        np.save(out_dir / f"{name}_codes.npy", pcodes)
        save_multi_interest_parquet(
            uids, codes, mass, proto_ids, valid,
            split=name, run_name=out_name, out_dir=out_dir,
        )
        return {
            "codes_primary": pcodes,
            "codes_multi": codes,
            "mass": mass,
            "valid": valid,
        }

    arts = {
        "train": _encode_split("train", train_seq, train_uids),
        "val":   _encode_split("val", val_prefix, val_uids),
        "test":  _encode_split("test", test_prefix, test_uids),
    }

    model.save(out_dir / "model.npz")
    extraction = {
        "source_run": args.source_run,
        "cfg": cfg.to_dict(),
        "out_name": out_name,
        "n_items": int(item_emb.shape[0]),
        "n_active_items": int(active_mask.sum()),
        "temporal_cutoffs": cutoffs,
        "split_set": args.split_set,
        "fit_diagnostics": {
            "n_train_users_with_interest": result.n_train_users,
            "n_train_interests": result.n_train_interests,
            "level_occupancy": result.level_occupancy,
            "level_perplexity": result.level_perplexity,
            "mean_reconstruction_cosine": result.mean_reconstruction_cosine,
            "mean_top_interest_mass": result.mean_top_interest_mass,
            "mean_valid_interest_count": result.mean_valid_interest_count,
        },
        "split_diagnostics": {
            name: {
                "n_users": int(len(arts[name]["codes_primary"])),
                "valid_user_rate": float(arts[name]["valid"].any(axis=1).mean()),
                "mean_valid_interest_count": float(arts[name]["valid"].sum(axis=1).mean()),
                "mean_primary_interest_mass": float(arts[name]["mass"][:, 0].mean()),
            } for name in ("train", "val", "test")
        },
    }
    (out_dir / "extraction.json").write_text(json.dumps(extraction, indent=2), encoding="utf-8")
    log(f"done, artefacts at {out_dir}")


if __name__ == "__main__":
    main()
