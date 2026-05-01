"""Temporal stability: first-half / second-half code agreement."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Callable

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402
import torch  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

from src.data import (  # noqa: E402
    ITEM_EMBEDDINGS_PARQUET,
    RESULTS_DIR,
    SAVED_DIR,
    load_item_id_map,
    load_user_ids,
)
from src.sasrec.collate import collate_eval  # noqa: E402
from src.sasrec.dataset import EvalStateDataset, load_prefix_sequences  # noqa: E402
from src.sasrec.model import SASRec  # noqa: E402
from src.utils.seed import resolve_device  # noqa: E402

from research.hskmeans.model import HSKMeansQuantizer  # noqa: E402
from research.rkmeans.model import RKMeansQuantizer  # noqa: E402
from research.tiger.quantize import QuantizeForwardMode  # noqa: E402
from research.tiger.tiger_rqvae import TigerRQVAE  # noqa: E402
from src.rqvae.model import RQVAE  # noqa: E402


logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)



def _load_audio_embeddings_for_content(item_id_map) -> torch.Tensor:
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


def _load_sasrec_content(seed: int, n_items: int, device: torch.device) -> SASRec:
    run_dir = SAVED_DIR / f"sasrec_content_seed{seed}"
    cfg = OmegaConf.load(run_dir / "config.yaml")
    item_map = load_item_id_map()
    audio = _load_audio_embeddings_for_content(item_map)
    model = SASRec(
        n_items=n_items,
        max_seq_len=cfg.model.max_seq_len,
        d_model=cfg.model.d_model,
        n_heads=cfg.model.n_heads,
        n_layers=cfg.model.n_layers,
        item_source="pretrained",
        audio_embeddings=audio,
        dim_feedforward=cfg.model.dim_feedforward,
        dropout=cfg.model.dropout,
        layer_norm_eps=cfg.model.layer_norm_eps,
        init_range=cfg.model.init_range,
    ).to(device)
    state = torch.load(run_dir / "model_best.pth", map_location=device, weights_only=True)
    model.load_state_dict(state["model_state_dict"])
    model.eval()
    return model



def _load_rqvae(seed: int, device: torch.device) -> RQVAE:
    run_dir = SAVED_DIR / f"rqvae_D4_K256_seed{seed}"
    cfg = OmegaConf.load(run_dir / "config.yaml")
    state = torch.load(run_dir / "model_best.pth", map_location=device, weights_only=True)
    ks = int(cfg.model.K) if isinstance(cfg.model.K, int) else [int(k) for k in cfg.model.K]
    model = RQVAE(
        d=int(state.get("d", 64)),
        D=int(cfg.model.D),
        K=ks,
        ema_decay=float(cfg.model.ema_decay),
        dead_code_threshold=float(cfg.model.dead_code_threshold),
        init_range=float(cfg.model.init_range),
        laplace_eps=float(cfg.model.laplace_eps),
    ).to(device)
    model.load_state_dict(state["model_state_dict"])
    model.eval()
    return model


def _load_rkmeans(seed: int, device: torch.device) -> RKMeansQuantizer:
    run_dir = REPO_ROOT / "research" / "rkmeans" / "saved" / f"rkmeans_D4_K256_seed{seed}"
    state = torch.load(run_dir / "model_best.pth", map_location=device, weights_only=True)
    D = int(state["D"])
    ks = [int(k) for k in state["K_per_level"]]
    decorr = bool(state["decorrelate"])
    d = int(state["d"])
    model = RKMeansQuantizer(d=d, D=D, K=ks, decorrelate=decorr).to(device)
    model.load_state_dict(state["model_state_dict"])
    model.mark_fitted()
    model.eval()
    return model


def _load_hskmeans(seed: int, device: torch.device) -> HSKMeansQuantizer:
    run_dir = REPO_ROOT / "research" / "hskmeans" / "saved" / f"hskmeans_B16-8-8_m5_seed{seed}"
    state = torch.load(run_dir / "model_best.pth", map_location=device, weights_only=True)
    model = HSKMeansQuantizer(
        d=int(state["d"]),
        branching=[int(k) for k in state["branching"]],
        nodes_per_level=[int(n) for n in state["nodes_per_level"]],
    ).to(device)
    model.load_state_dict(state["model_state_dict"])
    model.mark_fitted()
    model.eval()
    return model


def _load_tiger(seed: int, device: torch.device) -> TigerRQVAE:
    run_dir = REPO_ROOT / "research" / "tiger" / "saved" / f"tiger_user_tuned_K256_D3_seed{seed}"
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
    return model



def _split_sequences(
    prefix_sequences: dict[int, np.ndarray],
    user_ids_filter: set[int],
    min_events: int,
) -> tuple[dict[int, np.ndarray], dict[int, np.ndarray]]:
    first: dict[int, np.ndarray] = {}
    second: dict[int, np.ndarray] = {}
    for uid, seq in prefix_sequences.items():
        if uid not in user_ids_filter:
            continue
        n = int(seq.shape[0])
        if n < min_events:
            continue
        mid = n // 2
        first[int(uid)] = seq[:mid]
        second[int(uid)] = seq[mid:]
    return first, second


@torch.no_grad()
def _encode_users(
    model: SASRec,
    prefix_sequences: dict[int, np.ndarray],
    max_seq_len: int,
    batch_size: int,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    ds = EvalStateDataset(prefix_sequences, max_seq_len=max_seq_len, user_ids_filter=None)
    loader = DataLoader(
        ds,
        batch_size=batch_size,
        collate_fn=collate_eval,
        shuffle=False,
        pin_memory=(device.type == "cuda"),
    )
    model.eval()
    uid_chunks: list[np.ndarray] = []
    z_chunks: list[np.ndarray] = []
    for batch in loader:
        items = batch["items"].to(device, non_blocking=(device.type == "cuda"))
        lengths = batch["lengths"].to(device, non_blocking=(device.type == "cuda"))
        z = model.encode_full_history(items, lengths, pooling="mean")
        uid_chunks.append(batch["uids"].numpy())
        z_chunks.append(z.detach().cpu().numpy().astype(np.float32))
    uids = np.concatenate(uid_chunks).astype(np.int64)
    vecs = np.concatenate(z_chunks, axis=0)
    assert np.all(uids[:-1] < uids[1:]), "user_ids must be sorted ASC"
    return uids, vecs



@torch.no_grad()
def _tokenize(
    model: torch.nn.Module,
    vecs: np.ndarray,
    device: torch.device,
    batch_size: int,
    tokenizer_name: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(codes: (N, D) int64, z_q: (N, d) float32)``."""
    codes_chunks: list[np.ndarray] = []
    zq_chunks: list[np.ndarray] = []
    n = vecs.shape[0]
    for s in range(0, n, batch_size):
        e = min(s + batch_size, n)
        x = torch.from_numpy(vecs[s:e]).to(device)
        if tokenizer_name == "tiger":
            out = model(x, gumbel_t=1.0)
            codes = out.codes
            z_q = model.reconstruct_from_codes(codes)
        elif tokenizer_name == "hskmeans":
            codes = model.encode(x)
            z_q = model.reconstruct(codes)
        else:
            codes = model.encode(x)
            z_q = model.reconstruct(codes)
        codes_chunks.append(codes.cpu().numpy().astype(np.int64))
        zq_chunks.append(z_q.cpu().numpy().astype(np.float32))
    return np.concatenate(codes_chunks, axis=0), np.concatenate(zq_chunks, axis=0)



def _cosine_rows(a: np.ndarray, b: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    na = np.linalg.norm(a, axis=1).clip(min=eps)
    nb = np.linalg.norm(b, axis=1).clip(min=eps)
    return (a * b).sum(axis=1) / (na * nb)


def _agreement_metrics(
    codes_first: np.ndarray,
    codes_second: np.ndarray,
    z_q_first: np.ndarray,
    z_q_second: np.ndarray,
    z_first: np.ndarray,
    z_second: np.ndarray,
) -> dict[str, float]:
    """Compute per-level, prefix, full-tuple agreement + cosine stats + random baseline."""
    assert codes_first.shape == codes_second.shape, (codes_first.shape, codes_second.shape)
    n, D = codes_first.shape

    metrics: dict[str, float] = {
        "n_users": float(n),
        "D": float(D),
    }

    for k in range(D):
        c1 = codes_first[:, k]
        c2 = codes_second[:, k]
        agree = float((c1 == c2).mean())
        metrics[f"level_{k+1}_agreement"] = agree

        vals1, counts1 = np.unique(c1, return_counts=True)
        p1 = dict(zip(vals1.tolist(), (counts1 / n).tolist()))
        vals2, counts2 = np.unique(c2, return_counts=True)
        p2 = dict(zip(vals2.tolist(), (counts2 / n).tolist()))
        common = set(p1) & set(p2)
        baseline = float(sum(p1[v] * p2[v] for v in common))
        metrics[f"level_{k+1}_baseline_random"] = baseline
        metrics[f"level_{k+1}_lift"] = agree - baseline
        metrics[f"level_{k+1}_unique_first"] = float(len(p1))
        metrics[f"level_{k+1}_unique_second"] = float(len(p2))
        metrics[f"level_{k+1}_top1_share_first"] = float(counts1.max() / n)
        metrics[f"level_{k+1}_top1_share_second"] = float(counts2.max() / n)

    prefix_mask = np.ones(n, dtype=bool)
    for k in range(D):
        prefix_mask &= codes_first[:, k] == codes_second[:, k]
        metrics[f"prefix_{k+1}_agreement"] = float(prefix_mask.mean())

    metrics["full_tuple_agreement"] = float(prefix_mask.mean())

    cos_q = _cosine_rows(z_q_first, z_q_second)
    metrics["cos_zq_mean"] = float(cos_q.mean())
    metrics["cos_zq_median"] = float(np.median(cos_q))
    metrics["cos_zq_p10"] = float(np.percentile(cos_q, 10))

    cos_z = _cosine_rows(z_first, z_second)
    metrics["cos_z_mean"] = float(cos_z.mean())
    metrics["cos_z_median"] = float(np.median(cos_z))
    metrics["cos_z_p10"] = float(np.percentile(cos_z, 10))

    rng = np.random.default_rng(seed=12345)
    perm = rng.permutation(n)
    fixed = np.where(perm == np.arange(n))[0]
    if fixed.size > 0:
        perm[fixed] = perm[(fixed + 1) % n]
    cos_z_shuf = _cosine_rows(z_first, z_second[perm])
    metrics["cos_z_shuffled_mean"] = float(cos_z_shuf.mean())
    metrics["cos_z_lift"] = float(cos_z.mean() - cos_z_shuf.mean())
    cos_q_shuf = _cosine_rows(z_q_first, z_q_second[perm])
    metrics["cos_zq_shuffled_mean"] = float(cos_q_shuf.mean())
    metrics["cos_zq_lift"] = float(cos_q.mean() - cos_q_shuf.mean())
    metrics["cos_z_auc"] = float((cos_z > cos_z_shuf).mean())
    metrics["cos_zq_auc"] = float((cos_q > cos_q_shuf).mean())

    return metrics



def run_for_seed(
    seed: int,
    tokenizer_specs: list[tuple[str, Callable[[int, torch.device], torch.nn.Module]]],
    min_events: int,
    max_seq_len: int,
    batch_size: int,
    device: torch.device,
) -> list[dict[str, float | str | int]]:
    """Produce per-(seed, tokenizer) metric rows."""
    logger.info(f"=== seed {seed} ===")

    item_map = load_item_id_map()
    n_items = item_map.n_items

    prefix_sequences = load_prefix_sequences("full", "test", item_map)
    test_uids = set(load_user_ids("full", "test").numpy().tolist())

    first_seqs, second_seqs = _split_sequences(prefix_sequences, test_uids, min_events)
    logger.info(
        f"test users: {len(test_uids)} total; kept {len(first_seqs)} "
        f"(min_events={min_events})"
    )

    sasrec = _load_sasrec_content(seed, n_items=n_items, device=device)
    uids1, z_first = _encode_users(sasrec, first_seqs, max_seq_len, batch_size, device)
    uids2, z_second = _encode_users(sasrec, second_seqs, max_seq_len, batch_size, device)
    assert np.array_equal(uids1, uids2), "uid ordering diverged between halves"
    del sasrec
    if device.type == "cuda":
        torch.cuda.empty_cache()

    rows: list[dict[str, float | str | int]] = []
    for tok_name, loader in tokenizer_specs:
        try:
            tok = loader(seed, device)
        except FileNotFoundError as exc:
            logger.warning(f"  [{tok_name}] checkpoint missing for seed {seed}: {exc}")
            continue
        tok_kind = tok_name.split("_")[0]
        codes_first, zq_first = _tokenize(tok, z_first, device, batch_size, tok_kind)
        codes_second, zq_second = _tokenize(tok, z_second, device, batch_size, tok_kind)
        stats = _agreement_metrics(
            codes_first, codes_second, zq_first, zq_second, z_first, z_second
        )
        stats.update({"seed": seed, "tokenizer": tok_name})
        rows.append(stats)
        logger.info(
            f"  [{tok_name}] lvl1_agr={stats['level_1_agreement']:.4f} "
            f"(baseline {stats['level_1_baseline_random']:.4f}, lift {stats['level_1_lift']:+.4f}) "
            f"| full_tuple={stats['full_tuple_agreement']:.4f} "
            f"| cos_zq_mean={stats['cos_zq_mean']:.4f} "
            f"| cos_z_mean={stats['cos_z_mean']:.4f}"
        )
        del tok
        if device.type == "cuda":
            torch.cuda.empty_cache()

    return rows


def _summarize(df: pl.DataFrame) -> pl.DataFrame:
    id_cols = ["tokenizer"]
    value_cols = [c for c in df.columns if c not in id_cols + ["seed"]]
    aggs: list[pl.Expr] = []
    for c in value_cols:
        col = pl.col(c)
        if df.schema[c] in (pl.Utf8, pl.String):
            aggs.append(col.first().alias(c))
        else:
            aggs.append(col.mean().alias(f"{c}_mean"))
            aggs.append(col.std(ddof=1).alias(f"{c}_std"))
    return df.group_by(id_cols).agg(aggs).sort("tokenizer")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    ap.add_argument("--min_events", type=int, default=20,
                    help="drop users whose test prefix has fewer events")
    ap.add_argument("--max_seq_len", type=int, default=200)
    ap.add_argument("--batch_size", type=int, default=1024)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out_flat", type=str,
                    default=str(RESULTS_DIR / "temporal_stability.csv"))
    ap.add_argument("--out_summary", type=str,
                    default=str(RESULTS_DIR / "temporal_stability_summary.csv"))
    args = ap.parse_args()

    device = resolve_device(args.device)
    logger.info(f"device={device}")

    tokenizer_specs: list[tuple[str, Callable[[int, torch.device], torch.nn.Module]]] = [
        ("rqvae_D4_K256", _load_rqvae),
        ("rkmeans_D4_K256", _load_rkmeans),
        ("hskmeans_B16-8-8", _load_hskmeans),
        ("tiger_tuned_K256_D3", _load_tiger),
    ]

    all_rows: list[dict[str, float | str | int]] = []
    for seed in args.seeds:
        all_rows.extend(
            run_for_seed(
                seed=seed,
                tokenizer_specs=tokenizer_specs,
                min_events=args.min_events,
                max_seq_len=args.max_seq_len,
                batch_size=args.batch_size,
                device=device,
            )
        )

    df = pl.DataFrame(all_rows)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    df.write_csv(args.out_flat)
    logger.info(f"wrote flat CSV: {args.out_flat} ({df.height} rows)")

    summary = _summarize(df)
    summary.write_csv(args.out_summary)
    logger.info(f"wrote summary CSV: {args.out_summary} ({summary.height} rows)")

    short = (
        df.group_by("tokenizer")
        .agg(
            [
                pl.col("level_1_agreement").mean().alias("lvl1_agr_mean"),
                pl.col("level_1_baseline_random").mean().alias("lvl1_baseline_mean"),
                pl.col("level_1_lift").mean().alias("lvl1_lift_mean"),
                pl.col("full_tuple_agreement").mean().alias("full_tuple_mean"),
                pl.col("cos_zq_mean").mean().alias("cos_zq_mean"),
                pl.col("cos_z_mean").mean().alias("cos_z_mean"),
                pl.col("n_users").first().alias("n_users"),
            ]
        )
        .sort("tokenizer")
    )
    print(short)


if __name__ == "__main__":
    main()
