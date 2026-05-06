"""Train CodeOnlyMF (code-only recommendations)."""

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
from torch.utils.data import DataLoader  # noqa: E402

from src.codemf import (  # noqa: E402
    CodeMFTrainDataset,
    CodeMFTrainer,
    CodeOnlyMF,
    collate_codemf_train,
    evaluate_codemf_with_context,
)
from src.data import (  # noqa: E402
    ARTIFACTS_DIR,
    ITEM_EMBEDDINGS_PARQUET,
    SAVED_DIR,
    load_item_id_map,
    load_popularity,
    resolve_split_parquet,
)
from src.sasrec import (  # noqa: E402
    EvalContext,
    SampledSoftmaxLoss,
    TrainerConfig,
    load_user_sequences,
)
from src.utils.io import save_metrics  # noqa: E402
from src.utils.seed import resolve_device, set_seed  # noqa: E402


logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


def _load_user_codes(
    codes_run_name: str,
    codes_root: Path | None = None,
) -> dict[str, dict[int, np.ndarray]]:
    """Load per-split user codes from ``<codes_root>/<codes_run_name>/``."""
    base = codes_root if codes_root is not None else (ARTIFACTS_DIR / "user_codes")
    codes_dir = base / codes_run_name
    assert codes_dir.exists(), (
        f"{codes_dir} missing — has the codes run been built for {codes_run_name}?"
    )
    out: dict[str, dict[int, np.ndarray]] = {}
    for split in ("train", "val", "test"):
        codes_path = codes_dir / f"{split}_codes.npy"
        uids_path = codes_dir / f"{split}_user_ids.npy"
        assert codes_path.exists() and uids_path.exists(), (
            f"missing {codes_path} or {uids_path}"
        )
        codes = np.load(codes_path).astype(np.int64)
        uids = np.load(uids_path).astype(np.int64)
        assert codes.shape[0] == uids.shape[0]
        out[split] = {int(uid): codes[i] for i, uid in enumerate(uids)}
    return out


def _maybe_apply_uid_stable_permutation(
    splits: dict[str, dict[int, np.ndarray]],
    permute_seed: int,
) -> dict[str, dict[int, np.ndarray]]:
    """Donor-uid swap shared across splits — Sprint 6 H10b sanity control."""
    rng = np.random.default_rng(permute_seed)
    all_uids = sorted(set().union(*(s.keys() for s in splits.values())))
    perm = rng.permutation(len(all_uids))
    donor_by_uid = {all_uids[i]: all_uids[perm[i]] for i in range(len(all_uids))}
    out: dict[str, dict[int, np.ndarray]] = {}
    for split, codes_by_uid in splits.items():
        new = {}
        for uid, _code in codes_by_uid.items():
            donor = donor_by_uid[uid]
            new[uid] = codes_by_uid.get(donor, codes_by_uid[uid])
        out[split] = new
    return out


def _maybe_encode_prefix(
    splits: dict[str, dict[int, np.ndarray]],
    *,
    code_kind: str,
    prefix_vocab_run: str | None,
) -> tuple[dict[str, dict[int, np.ndarray]], tuple[int, ...] | None]:
    """If ``code_kind == 'prefix_tokens'``, remap codes through frozen vocab."""
    if code_kind != "prefix_tokens":
        return splits, None
    if prefix_vocab_run is None:
        raise ValueError(
            "code_kind=prefix_tokens requires prefix_vocab_run to be set"
        )
    from src.semantic_ids.prefix_tokens import (  # noqa: WPS433
        encode_prefix,
        load_vocab,
    )
    vocab_path = (
        REPO_ROOT / "artifacts" / "prefix_vocab" / prefix_vocab_run / "user_vocab.json"
    )
    if not vocab_path.exists():
        raise FileNotFoundError(
            f"prefix vocab missing: {vocab_path}. Run scripts/build_prefix_vocab.py first."
        )
    vocab = load_vocab(vocab_path)
    out: dict[str, dict[int, np.ndarray]] = {}
    for split, codes_by_uid in splits.items():
        out[split] = {}
        for uid, code in codes_by_uid.items():
            encoded, _ = encode_prefix(code[None, :], vocab)
            out[split][uid] = encoded[0].astype(np.int64)
    return out, vocab.sizes


def _flatten_metrics(nested: dict[str, dict[int, float]]) -> dict[str, float]:
    return {
        f"{name}@{k}": float(v) for name, per_k in nested.items() for k, v in per_k.items()
    }


@hydra.main(version_base=None, config_path="../configs")
def main(cfg: DictConfig) -> None:
    cudnn_det = bool(OmegaConf.select(cfg, "trainer.cudnn_deterministic", default=True))
    set_seed(cfg.trainer.seed, cudnn_deterministic=cudnn_det)
    device = resolve_device(cfg.trainer.device)
    use_cuda = device.type == "cuda"
    logger.info(
        f"model={cfg.model_name} run={cfg.run_name} "
        f"split_set={cfg.data.split_set} seed={cfg.trainer.seed} device={device}"
    )

    item_map = load_item_id_map()
    popularity = load_popularity(ITEM_EMBEDDINGS_PARQUET, item_map)

    codes_root_raw = OmegaConf.select(cfg, "codes_dir", default=None)
    codes_run_name = OmegaConf.select(
        cfg, "codes_run_name", default=str(cfg.rqvae_run_name)
    )
    code_variant = str(OmegaConf.select(cfg, "code_variant", default="real"))
    code_kind = str(OmegaConf.select(cfg, "model.code_kind", default="learnable"))
    prefix_vocab_run = OmegaConf.select(cfg, "prefix_vocab_run", default=None)

    if codes_root_raw is None:
        codes_root = None
    else:
        cr = Path(str(codes_root_raw))
        codes_root = cr if cr.is_absolute() else REPO_ROOT / cr

    user_codes_per_split = _load_user_codes(
        codes_run_name=codes_run_name, codes_root=codes_root
    )
    if code_variant == "permuted_uidstable":
        permute_seed = int(OmegaConf.select(cfg, "permute_seed", default=cfg.trainer.seed))
        user_codes_per_split = _maybe_apply_uid_stable_permutation(
            user_codes_per_split, permute_seed=permute_seed
        )
        logger.info(
            f"applied uid-stable permutation with seed={permute_seed} (sanity control)"
        )
    elif code_variant != "real":
        raise ValueError(
            f"unknown code_variant {code_variant!r} (expected real or permuted_uidstable)"
        )

    user_codes_per_split, code_K_per_level = _maybe_encode_prefix(
        user_codes_per_split,
        code_kind=code_kind,
        prefix_vocab_run=prefix_vocab_run,
    )
    if code_K_per_level is not None:
        logger.info(
            f"prefix-token encoding: K_per_level={code_K_per_level}"
        )
    logger.info(
        f"codes from {codes_run_name}: "
        f"train={len(user_codes_per_split['train'])} "
        f"val={len(user_codes_per_split['val'])} "
        f"test={len(user_codes_per_split['test'])} "
        f"variant={code_variant} kind={code_kind}"
    )

    model = CodeOnlyMF(
        n_items=item_map.n_items,
        d_model=int(cfg.model.d_model),
        D=int(cfg.model.D),
        K=int(cfg.model.K),
        init_range=float(cfg.model.init_range),
        code_kind=code_kind,
        code_K_per_level=code_K_per_level,
    ).to(device)
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"codemf trainable params: {n_trainable}")

    loss_fn = SampledSoftmaxLoss(
        item_encoder=model.item_encoder,
        n_items=item_map.n_items,
        popularity=popularity,
        n_uniform=int(cfg.trainer.n_uniform_negatives),
        init_temperature=float(cfg.trainer.init_temperature),
        max_n_pos_per_step=int(
            OmegaConf.select(cfg, "trainer.max_n_pos_per_step", default=0)
        ),
    ).to(device)

    train_sequences = load_user_sequences(
        [resolve_split_parquet(cfg.data.split_set, "train")], item_map
    )
    train_ds = CodeMFTrainDataset(
        sequences=train_sequences,
        user_codes=user_codes_per_split["train"],
        max_seq_len=int(cfg.trainer.max_seq_len),
    )
    logger.info(
        f"train users: {len(train_ds)} "
        f"(dropped {len(train_sequences) - len(train_ds)} without codes or too-short history)"
    )

    num_workers = int(cfg.trainer.num_workers) if use_cuda else 0
    train_loader = DataLoader(
        train_ds,
        batch_size=int(cfg.trainer.batch_size),
        collate_fn=collate_codemf_train,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=use_cuda,
        persistent_workers=(use_cuda and num_workers > 0),
        drop_last=False,
    )

    run_dir = SAVED_DIR / cfg.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    with open(run_dir / "config.yaml", "w", encoding="utf-8") as f:
        f.write(OmegaConf.to_yaml(cfg))

    writer = None
    if cfg.wandb.enabled:
        from src.logger import WandBWriter

        project_config = OmegaConf.to_container(cfg, resolve=True, throw_on_missing=True)
        writer = WandBWriter(
            project_config=project_config,
            project_name=cfg.wandb.project,
            entity=cfg.wandb.entity,
            run_name=cfg.run_name,
            mode=cfg.wandb.mode,
            tags=list(cfg.wandb.tags),
        )

    val_ctx = EvalContext.build(item_map, cfg.data.split_set, "val")
    val_codes = user_codes_per_split["val"]

    def val_eval_fn(inst: torch.nn.Module) -> dict[str, float]:
        out = evaluate_codemf_with_context(
            inst,  # type: ignore[arg-type]
            item_id_map=item_map,
            ctx=val_ctx,
            user_codes=val_codes,
            batch_size=int(cfg.trainer.eval_batch_size),
            device=device,
            metric_names=[cfg.trainer.tuning_metric],
            primary_k=int(cfg.data.primary_k),
            show_progress=False,
        )
        return _flatten_metrics(out["metrics"])

    trainer = CodeMFTrainer(
        model=model,
        loss_fn=loss_fn,
        eval_fn=val_eval_fn,
        cfg=TrainerConfig(
            epochs=int(cfg.trainer.epochs),
            lr=float(cfg.trainer.lr),
            weight_decay=float(cfg.trainer.weight_decay),
            grad_clip_norm=float(cfg.trainer.grad_clip_norm),
            eval_every=int(cfg.trainer.eval_every),
            early_stopping_patience=int(cfg.trainer.early_stopping_patience),
            tuning_metric=str(cfg.trainer.tuning_metric),
            log_every=int(cfg.trainer.log_every),
        ),
        save_dir=run_dir,
        device=device,
        writer=writer,
    )

    try:
        trainer.fit(train_loader)

        k_values = list(cfg.data.k_values)
        metric_names = [f"{m}@{k}" for m in cfg.data.metrics for k in k_values]

        test_ctx = EvalContext.build(item_map, cfg.data.split_set, "test")
        test_codes = user_codes_per_split["test"]

        results: dict[str, object] = {}
        per_user_rows: list[dict[str, float | int | str]] = []
        for split, ctx, codes_split in (
            ("val", val_ctx, val_codes),
            ("test", test_ctx, test_codes),
        ):
            out = evaluate_codemf_with_context(
                model,
                item_id_map=item_map,
                ctx=ctx,
                user_codes=codes_split,
                batch_size=int(cfg.trainer.eval_batch_size),
                device=device,
                metric_names=metric_names,
                primary_k=int(cfg.data.primary_k),
                show_progress=False,
            )
            results[split] = out["metrics"]
            uids = out["per_user"]["user_ids"]
            recall = out["per_user"]["recall"]
            ndcg = out["per_user"]["ndcg"]
            for uid, r, n in zip(uids.tolist(), recall.tolist(), ndcg.tolist(), strict=True):
                per_user_rows.append(
                    {"split": split, "uid": int(uid), "recall": float(r), "ndcg": float(n)}
                )

        save_metrics(run_dir / "metrics.json", results)
        pl.DataFrame(per_user_rows).write_parquet(run_dir / "per_user.parquet")

        if writer is not None:
            writer.set_step(trainer.step, mode="final")
            flat_final: dict[str, float] = {}
            for split_name, split_metrics in results.items():
                for metric_name, per_k in split_metrics.items():
                    for k_val, v in per_k.items():
                        flat_final[f"{split_name}/{metric_name}@{k_val}"] = float(v)
            flat_final["best_val_metric"] = float(trainer.best_metric)
            flat_final["best_step"] = float(trainer.best_step)
            flat_final["total_steps"] = float(trainer.step)
            writer.add_scalars(flat_final)
            writer.set_summary(
                {
                    **{f"final/{key}": value for key, value in flat_final.items()},
                    "best/val_metric": float(trainer.best_metric),
                    "best/step": int(trainer.best_step),
                }
            )

        logger.info(
            f"DONE. run_dir={run_dir} best val {cfg.trainer.tuning_metric}={trainer.best_metric:.5f}"
        )
    finally:
        if writer is not None:
            writer.finish()


if __name__ == "__main__":
    main()
