"""Ablation: continue-train SASRec-ID alone with the same HPs as unfrozen joint."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import polars as pl  # noqa: E402
import torch  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

from src.data import (  # noqa: E402
    ITEM_EMBEDDINGS_PARQUET,
    SAVED_DIR,
    load_item_id_map,
    load_popularity,
    resolve_split_parquet,
)
from src.sasrec import (  # noqa: E402
    EvalContext,
    SASRec,
    SampledSoftmaxLoss,
    SASRecTrainer,
    TrainerConfig,
    TrainSequenceDataset,
    collate_train,
    evaluate_with_context,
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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--split-set", default="full")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    set_seed(args.seed, cudnn_deterministic=True)
    device = resolve_device(args.device)

    base_dir = SAVED_DIR / f"sasrec_id_seed{args.seed}"
    base_cfg_path = base_dir / "config.yaml"
    base_ckpt_path = base_dir / "model_best.pth"
    assert base_cfg_path.exists() and base_ckpt_path.exists(), (
        f"baseline SASRec-ID checkpoint missing at {base_dir}"
    )
    base_cfg = OmegaConf.load(base_cfg_path)
    assert base_cfg.item_source == "trainable", (
        "ablation expects SASRec-ID (item_source=trainable)"
    )

    item_map = load_item_id_map()
    popularity = load_popularity(ITEM_EMBEDDINGS_PARQUET, item_map)

    model = SASRec(
        n_items=item_map.n_items,
        max_seq_len=base_cfg.model.max_seq_len,
        d_model=base_cfg.model.d_model,
        n_heads=base_cfg.model.n_heads,
        n_layers=base_cfg.model.n_layers,
        item_source="trainable",
        audio_embeddings=None,
        dim_feedforward=base_cfg.model.dim_feedforward,
        dropout=base_cfg.model.dropout,
        layer_norm_eps=base_cfg.model.layer_norm_eps,
        init_range=base_cfg.model.init_range,
    ).to(device)
    state = torch.load(base_ckpt_path, map_location=device, weights_only=True)
    model.load_state_dict(state["model_state_dict"])
    logger.info(f"loaded SASRec-ID checkpoint from {base_ckpt_path}")

    BATCH_SIZE = 64
    EVAL_BATCH_SIZE = 32
    LR = 1e-4
    WEIGHT_DECAY = 1e-4
    INIT_TAU = 0.05
    N_UNIFORM = 2048
    MAX_N_POS_PER_STEP = 1024

    loss_fn = SampledSoftmaxLoss(
        item_encoder=model.item_encoder,
        n_items=item_map.n_items,
        popularity=popularity,
        n_uniform=N_UNIFORM,
        init_temperature=INIT_TAU,
        max_n_pos_per_step=MAX_N_POS_PER_STEP,
    ).to(device)
    if "loss_state_dict" in state:
        loss_fn.load_state_dict(state["loss_state_dict"])
        logger.info(f"resumed loss state (log_tau={float(loss_fn.log_tau.item()):.4f})")

    train_seq = load_user_sequences(
        [resolve_split_parquet(args.split_set, "train")], item_map
    )
    train_ds = TrainSequenceDataset(train_seq, max_seq_len=base_cfg.model.max_seq_len)
    train_loader = DataLoader(
        train_ds,
        batch_size=BATCH_SIZE,
        collate_fn=collate_train,
        shuffle=True,
        num_workers=0,
        pin_memory=False,
        drop_last=False,
    )
    logger.info(f"train users: {len(train_ds)}, batch_size={BATCH_SIZE}")

    run_dir = SAVED_DIR / f"sasrec_id_ft_seed{args.seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(
        OmegaConf.create(
            {
                "ablation": "sasrec_id_finetune (no codes)",
                "init_from": str(base_ckpt_path),
                "seed": args.seed,
                "split_set": args.split_set,
                "epochs": args.epochs,
                "batch_size": BATCH_SIZE,
                "eval_batch_size": EVAL_BATCH_SIZE,
                "lr": LR,
                "weight_decay": WEIGHT_DECAY,
                "init_temperature": INIT_TAU,
                "n_uniform_negatives": N_UNIFORM,
                "max_n_pos_per_step": MAX_N_POS_PER_STEP,
            }
        ),
        run_dir / "config.yaml",
    )

    val_ctx = EvalContext.build(item_map, args.split_set, "val")

    def val_eval_fn(inst):
        out = evaluate_with_context(
            inst,
            item_id_map=item_map,
            ctx=val_ctx,
            max_seq_len=base_cfg.model.max_seq_len,
            batch_size=EVAL_BATCH_SIZE,
            device=device,
            metric_names=["ndcg@10"],
            primary_k=10,
            show_progress=False,
        )
        return {f"{name}@{k}": float(v) for name, per_k in out["metrics"].items() for k, v in per_k.items()}

    trainer = SASRecTrainer(
        model=model,
        loss_fn=loss_fn,
        eval_fn=val_eval_fn,
        cfg=TrainerConfig(
            epochs=args.epochs,
            lr=LR,
            weight_decay=WEIGHT_DECAY,
            grad_clip_norm=1.0,
            eval_every=2000,
            early_stopping_patience=3,
            tuning_metric="ndcg@10",
            log_every=50,
        ),
        save_dir=run_dir,
        device=device,
    )

    trainer.fit(train_loader)

    metric_names = ["recall@10", "ndcg@10", "hitrate@10", "recall@100", "ndcg@100", "coverage@10", "coverage@100"]
    test_ctx = EvalContext.build(item_map, args.split_set, "test")
    results: dict[str, object] = {}
    per_user_rows: list[dict] = []
    for split, ctx in (("val", val_ctx), ("test", test_ctx)):
        out = evaluate_with_context(
            model,
            item_id_map=item_map,
            ctx=ctx,
            max_seq_len=base_cfg.model.max_seq_len,
            batch_size=EVAL_BATCH_SIZE,
            device=device,
            metric_names=metric_names,
            primary_k=10,
            show_progress=False,
        )
        results[split] = out["metrics"]
        uids = out["per_user"]["user_ids"]
        recall = out["per_user"]["recall"]
        ndcg = out["per_user"]["ndcg"]
        for u, r, n in zip(uids.tolist(), recall.tolist(), ndcg.tolist(), strict=True):
            per_user_rows.append({"split": split, "uid": int(u), "recall": float(r), "ndcg": float(n)})

    results["best_val_metric"] = float(trainer.best_metric)
    results["best_step"] = int(trainer.best_step)
    save_metrics(run_dir / "metrics.json", results)
    pl.DataFrame(per_user_rows).write_parquet(run_dir / "per_user.parquet")

    logger.info(
        f"DONE. run_dir={run_dir} best val ndcg@10={trainer.best_metric:.5f}"
    )


if __name__ == "__main__":
    main()
