"""Train a weak baseline with optional semantic user codes."""

from __future__ import annotations

import logging
import json
import sys
from collections import defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import hydra  # noqa: E402
import numpy as np  # noqa: E402
import polars as pl  # noqa: E402
import torch  # noqa: E402
from omegaconf import DictConfig, OmegaConf  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

from src.data import (  # noqa: E402
    ARTIFACTS_DIR,
    ITEM_EMBEDDINGS_PARQUET,
    SAVED_DIR,
    load_item_id_map,
    load_popularity,
    resolve_split_parquet,
)
from src.fusion.code_source import build_permuted_user_codes  # noqa: E402
from src.sasrec import (  # noqa: E402
    EvalContext,
    SampledSoftmaxLoss,
    load_user_sequences,
)
from src.utils.io import save_metrics  # noqa: E402
from src.utils.seed import resolve_device, set_seed  # noqa: E402
from src.retrieval import build_user_item_matrix  # noqa: E402
from src.weakmodels import (  # noqa: E402
    WeakTrainDataset,
    WeakTrainer,
    WeakTrainerConfig,
    build_model,
    build_user_id_map,
    evaluate_weak,
)
from src.weakmodels.dataset import collate_weak_train  # noqa: E402
from src.weakmodels.models import NeuMFModel  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


def _build_uid_stable_permutation(
    user_ids_by_split: dict[str, np.ndarray],
    seed: int,
) -> dict[int, int]:
    """Build one uid->donor_uid mapping that is valid for every split."""
    split_sets = {split: set(int(u) for u in uids) for split, uids in user_ids_by_split.items()}
    all_uids = sorted(set().union(*split_sets.values()))

    groups: dict[tuple[bool, bool, bool], list[int]] = defaultdict(list)
    for uid in all_uids:
        key = tuple(uid in split_sets[split] for split in ("train", "val", "test"))
        groups[key].append(uid)

    rng = np.random.default_rng(seed)
    donor_by_uid: dict[int, int] = {}
    for uids in groups.values():
        uids_arr = np.asarray(sorted(uids), dtype=np.int64)
        donors = uids_arr[rng.permutation(uids_arr.shape[0])]
        for uid, donor_uid in zip(uids_arr.tolist(), donors.tolist(), strict=True):
            donor_by_uid[int(uid)] = int(donor_uid)
    return donor_by_uid


def _load_user_content_vectors(
    cfg: DictConfig,
) -> tuple[dict[str, dict[int, np.ndarray]], int]:
    """Load frozen SASRec-Content per-user vectors ``z_u^content``."""
    run_name = OmegaConf.select(cfg, "content_vector_run", default=None)
    if run_name is None:
        run_name = f"sasrec_content_seed{int(cfg.trainer.seed)}"
    run_dir = ARTIFACTS_DIR / "user_vectors" / str(run_name)
    if not run_dir.exists():
        raise FileNotFoundError(
            f"content_vector artefact missing: {run_dir}. Train SASRec-Content "
            f"first (scripts/train_sasrec_content.py) or set "
            f"cfg.content_vector_run explicitly."
        )

    splits_out: dict[str, dict[int, np.ndarray]] = {}
    d_content: int | None = None
    for split in ("train", "val", "test"):
        uids = np.load(run_dir / f"{split}_user_ids.npy").astype(np.int64)
        vecs = np.load(run_dir / f"{split}_vecs.npy").astype(np.float32)
        assert vecs.ndim == 2 and vecs.shape[0] == uids.shape[0], (
            f"{run_dir}/{split}_vecs.npy: shape {vecs.shape} inconsistent "
            f"with user_ids ({uids.shape[0]} users)"
        )
        if d_content is None:
            d_content = int(vecs.shape[1])
        else:
            assert int(vecs.shape[1]) == d_content, (
                f"{split}_vecs.npy d_content={vecs.shape[1]} differs from "
                f"train/val d_content={d_content}"
            )
        splits_out[split] = {int(uid): vecs[i] for i, uid in enumerate(uids)}
    assert d_content is not None
    return splits_out, d_content


def _load_user_codes(
    cfg: DictConfig,
) -> tuple[
    dict[str, dict[int, np.ndarray]],
    int,
    dict[int, int] | None,
    tuple[int, ...] | None,
]:
    """Load per-user codes for the requested tokenizer and seed."""
    variant = str(cfg.code_variant)
    D = int(cfg.model.code_D)

    if variant == "none":
        out: dict[str, dict[int, np.ndarray]] = {}
        for split in ("train", "val", "test"):
            uids_path = Path(cfg.codes_dir) / cfg.codes_run_name / f"{split}_user_ids.npy"
            if not uids_path.exists():
                codes_path = Path(cfg.codes_dir) / cfg.codes_run_name / f"{split}_codes.npy"
                raise FileNotFoundError(
                    f"{uids_path} missing (codes at {codes_path} presumably built — "
                    f"but we need user_ids.npy for the none-variant)"
                )
            uids = np.load(uids_path).astype(np.int64)
            zeros = {int(uid): np.zeros(D, dtype=np.int64) for uid in uids}
            out[split] = zeros
        return out, D, None, None

    if variant not in ("real", "permuted", "permuted_uidstable"):
        raise ValueError(
            "code_variant must be none/real/permuted/permuted_uidstable, "
            f"got {variant!r}"
        )

    codes_dir_raw = str(cfg.codes_dir)
    p = Path(codes_dir_raw)
    codes_base = p if p.is_absolute() else REPO_ROOT / p
    run_dir = codes_base / str(cfg.codes_run_name)
    assert run_dir.exists(), f"{run_dir} missing"
    permute_seed_base = int(cfg.permute_seed)

    raw_codes: dict[str, np.ndarray] = {}
    raw_uids: dict[str, np.ndarray] = {}
    for split in ("train", "val", "test"):
        codes = np.load(run_dir / f"{split}_codes.npy").astype(np.int64)
        uids = np.load(run_dir / f"{split}_user_ids.npy").astype(np.int64)
        assert codes.shape[0] == uids.shape[0]
        raw_codes[split] = codes
        raw_uids[split] = uids

    observed_D = raw_codes["train"].shape[1]
    assert observed_D >= D, (
        f"Code D in artifacts ({observed_D}) < config model.code_D ({D})"
    )
    if observed_D > D:
        logger.info(f"truncating codes to first {D} levels (artifact D={observed_D})")
        for split in ("train", "val", "test"):
            raw_codes[split] = raw_codes[split][:, :D]

    permutation_map: dict[int, int] | None = None
    if variant == "permuted_uidstable":
        permutation_map = _build_uid_stable_permutation(raw_uids, seed=permute_seed_base)

    out = {}
    for split in ("train", "val", "test"):
        codes = raw_codes[split]
        uids = raw_uids[split]
        if variant == "permuted":
            split_seed = permute_seed_base + {"train": 0, "val": 1, "test": 2}[split]
            codes = build_permuted_user_codes(codes, seed=split_seed)
        elif variant == "permuted_uidstable":
            assert permutation_map is not None
            code_by_uid = {int(uid): codes[i] for i, uid in enumerate(uids)}
            codes = np.stack(
                [code_by_uid[permutation_map[int(uid)]] for uid in uids],
                axis=0,
            )
        out[split] = {int(uid): codes[i] for i, uid in enumerate(uids)}

    K_per_level: tuple[int, ...] | None = None
    if str(cfg.model.code_kind) == "prefix_tokens":
        from src.semantic_ids.prefix_tokens import (  # noqa: WPS433
            encode_prefix,
            load_vocab,
        )
        prefix_vocab_run = OmegaConf.select(cfg, "prefix_vocab_run", default=None)
        if prefix_vocab_run is None:
            raise ValueError(
                "model.code_kind=prefix_tokens requires top-level "
                "cfg.prefix_vocab_run"
            )
        vocab_path = (
            REPO_ROOT / "artifacts" / "prefix_vocab" / str(prefix_vocab_run)
            / "user_vocab.json"
        )
        if not vocab_path.exists():
            raise FileNotFoundError(
                f"prefix vocab missing: {vocab_path}. Run "
                f"scripts/build_prefix_vocab.py --seed=<seed> first."
            )
        vocab = load_vocab(vocab_path)
        if vocab.depth != D:
            raise ValueError(
                f"vocab depth {vocab.depth} != model.code_D {D}; "
                f"are you using the right prefix_vocab_run?"
            )
        K_per_level = vocab.sizes
        for split in ("train", "val", "test"):
            for uid, code in list(out[split].items()):
                encoded, _ = encode_prefix(code[None, :], vocab)
                out[split][uid] = encoded[0].astype(np.int64)
        logger.info(
            "prefix-token encoding: K_per_level=%s for D=%d",
            K_per_level, D,
        )

    return out, D, permutation_map, K_per_level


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
        f"arch={cfg.model.arch} code_kind={cfg.model.code_kind} "
        f"variant={cfg.code_variant} seed={cfg.trainer.seed} device={device}"
    )

    item_map = load_item_id_map()
    popularity = load_popularity(ITEM_EMBEDDINGS_PARQUET, item_map)

    train_seq = load_user_sequences(
        [resolve_split_parquet(cfg.data.split_set, "train")], item_map
    )
    code_kind = str(cfg.model.code_kind)
    d_content: int | None = None
    permutation_map: dict[int, int] | None
    code_K_per_level: tuple[int, ...] | None
    if code_kind == "content_vector":
        variant = str(cfg.code_variant)
        if variant != "real":
            raise ValueError(
                f"code_kind='content_vector' supports only code_variant='real' "
                f"in Стадия 5 (got {variant!r}). Permutation controls for "
                f"continuous z_content require a dedicated pre-registration."
            )
        user_codes_per_split, d_content = _load_user_content_vectors(cfg)
        D_codes = 0
        permutation_map = None
        code_K_per_level = None
    else:
        user_codes_per_split, D_codes, permutation_map, code_K_per_level = _load_user_codes(cfg)
    user_id_map = build_user_id_map(
        [train_seq, user_codes_per_split["train"], user_codes_per_split["val"], user_codes_per_split["test"]]
    )
    n_users = len(user_id_map)
    logger.info(
        f"n_users={n_users} n_items={item_map.n_items} D_codes={D_codes} "
        f"d_content={d_content}"
    )

    model = build_model(
        name=str(cfg.model.arch),
        n_items=item_map.n_items,
        n_users=n_users,
        d_model=int(cfg.model.d_model),
        code_kind=code_kind,
        code_D=D_codes,
        code_K=int(cfg.model.code_K),
        code_K_per_level=code_K_per_level,
        d_content=d_content,
    ).to(device)
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"trainable params: {n_trainable}")

    loss_kind = str(cfg.trainer.loss_kind)
    loss_fn: torch.nn.Module | None = None
    if loss_kind == "sampled_softmax":
        loss_fn = SampledSoftmaxLoss(
            item_encoder=model.item_encoder,
            n_items=item_map.n_items,
            popularity=popularity,
            n_uniform=int(cfg.trainer.n_uniform_negatives),
            init_temperature=float(cfg.trainer.init_temperature),
            max_n_pos_per_step=int(cfg.trainer.max_n_pos_per_step),
        ).to(device)
    elif loss_kind == "neumf_bce":
        assert isinstance(model, NeuMFModel)
    else:
        raise ValueError(f"Unknown loss_kind {loss_kind!r}")

    train_ds = WeakTrainDataset(
        sequences=train_seq,
        user_codes=user_codes_per_split["train"],
        user_id_map=user_id_map,
        max_seq_len=int(cfg.data.max_seq_len),
    )
    logger.info(f"train users: {len(train_ds)}")

    train_loader = DataLoader(
        train_ds,
        batch_size=int(cfg.trainer.batch_size),
        collate_fn=collate_weak_train,
        shuffle=True,
        num_workers=int(cfg.trainer.num_workers) if use_cuda else 0,
        pin_memory=use_cuda,
        drop_last=False,
    )

    save_base_raw = OmegaConf.select(cfg, "save_dir_base", default=None)
    if save_base_raw:
        p = Path(save_base_raw)
        save_base = p if p.is_absolute() else REPO_ROOT / p
    else:
        save_base = SAVED_DIR
    run_dir = save_base / cfg.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    with open(run_dir / "config.yaml", "w", encoding="utf-8") as f:
        f.write(OmegaConf.to_yaml(cfg))
    if permutation_map is not None:
        with open(run_dir / "permutation_map.json", "w", encoding="utf-8") as f:
            json.dump(
                {
                    "variant": str(cfg.code_variant),
                    "seed": int(cfg.permute_seed),
                    "donor_uid_by_uid": {
                        str(uid): int(donor_uid)
                        for uid, donor_uid in sorted(permutation_map.items())
                    },
                },
                f,
                ensure_ascii=True,
            )

    val_ctx = EvalContext.build(item_map, cfg.data.split_set, "val")
    val_codes = user_codes_per_split["val"]

    def val_eval_fn(inst: torch.nn.Module) -> dict[str, float]:
        out = evaluate_weak(
            inst,
            item_id_map=item_map,
            ctx=val_ctx,
            user_codes=val_codes,
            user_id_map=user_id_map,
            max_seq_len=int(cfg.data.max_seq_len),
            batch_size=int(cfg.trainer.eval_batch_size),
            device=device,
            metric_names=[cfg.trainer.tuning_metric],
            primary_k=int(cfg.data.primary_k),
        )
        return _flatten_metrics(out["metrics"])

    sorted_uids = np.asarray(sorted(user_id_map.keys()), dtype=np.int64)
    seqs_for_csr = {
        int(uid): train_seq.get(int(uid), np.empty(0, dtype=np.int64))
        for uid in sorted_uids.tolist()
    }
    user_positives_listens = build_user_item_matrix(
        seqs_for_csr, sorted_uids, item_map.n_items
    )
    user_positives_csr = user_positives_listens.copy()
    user_positives_csr.data = (user_positives_csr.data > 0).astype(np.int8)
    user_positives_csr.eliminate_zeros()

    trainer = WeakTrainer(
        model=model,
        loss_fn=loss_fn,
        eval_fn=val_eval_fn,
        cfg=WeakTrainerConfig(
            epochs=int(cfg.trainer.epochs),
            lr=float(cfg.trainer.lr),
            weight_decay=float(cfg.trainer.weight_decay),
            grad_clip_norm=float(cfg.trainer.grad_clip_norm),
            eval_every=int(cfg.trainer.eval_every),
            early_stopping_patience=int(cfg.trainer.early_stopping_patience),
            tuning_metric=str(cfg.trainer.tuning_metric),
            log_every=int(cfg.trainer.log_every),
            loss_kind=loss_kind,
            neumf_n_neg=int(OmegaConf.select(cfg, "trainer.neumf_n_neg", default=64)),
        ),
        save_dir=run_dir,
        device=device,
        n_items=item_map.n_items,
        user_positives_csr=user_positives_csr,
    )

    trainer.fit(train_loader)

    metric_names = [f"{m}@{k}" for m in cfg.data.metrics for k in cfg.data.k_values]
    test_ctx = EvalContext.build(item_map, cfg.data.split_set, "test")
    test_codes = user_codes_per_split["test"]

    results: dict = {}
    per_user_rows = []
    for split, ctx, codes in (("val", val_ctx, val_codes), ("test", test_ctx, test_codes)):
        out = evaluate_weak(
            model,
            item_id_map=item_map,
            ctx=ctx,
            user_codes=codes,
            user_id_map=user_id_map,
            max_seq_len=int(cfg.data.max_seq_len),
            batch_size=int(cfg.trainer.eval_batch_size),
            device=device,
            metric_names=metric_names,
            primary_k=int(cfg.data.primary_k),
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

    logger.info(
        f"DONE. run_dir={run_dir} best val {cfg.trainer.tuning_metric}={trainer.best_metric:.5f}"
    )


if __name__ == "__main__":
    main()
