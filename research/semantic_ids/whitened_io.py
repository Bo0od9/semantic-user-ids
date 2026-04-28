"""Helper for loading an RQ-VAE quantizer (base or whitened)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from omegaconf import OmegaConf

from src.rqvae.model import RQVAE

from .preprocess import Whitening
from .whitened_model import WhitenedRQVAE


@dataclass
class LoadedQuantizer:
    """Result of ``load_quantizer``."""

    kind: str
    model: RQVAE | WhitenedRQVAE
    D: int
    Ks: list[int]
    d: int
    whitening: Whitening | None
    meta: dict[str, Any]


def _detect_kind(state: dict[str, Any]) -> str:
    """By state_dict content: a whitened wrapper has ``'mean_buf'`` and ``'A_buf'`` keys."""
    sd = state.get("model_state_dict", state)
    has_buffers = "mean_buf" in sd and "A_buf" in sd and "A_inv_buf" in sd
    wrapper_kind = state.get("wrapper_kind")
    if has_buffers or wrapper_kind == "whitened_rqvae":
        return "whitened"
    return "base"


def _load_base(run_dir: Path, device: torch.device) -> LoadedQuantizer:
    cfg = OmegaConf.load(run_dir / "config.yaml")
    state = torch.load(run_dir / "model_best.pth", map_location=device, weights_only=True)
    first_cb = state["model_state_dict"]["codebooks.0.codebook"]
    d_input = int(first_cb.shape[1])
    raw_K = cfg.model.K
    ks = [int(raw_K)] * int(cfg.model.D) if isinstance(raw_K, int) else [int(k) for k in raw_K]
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
    return LoadedQuantizer(
        kind="base",
        model=model,
        D=model.D,
        Ks=list(model.Ks),
        d=model.d,
        whitening=None,
        meta={
            "run_name": str(cfg.get("run_name", run_dir.name)),
            "source_run": str(cfg.source_run),
            "seed": int(cfg.trainer.seed),
        },
    )


def _load_whitened(run_dir: Path, device: torch.device) -> LoadedQuantizer:
    cfg = OmegaConf.load(run_dir / "config.yaml")
    state = torch.load(run_dir / "model_best.pth", map_location=device, weights_only=True)
    sd = state["model_state_dict"]

    inner_keys = [k for k in sd.keys() if k.startswith("inner.")]
    assert inner_keys, f"whitened checkpoint has no 'inner.*' keys: {list(sd.keys())[:5]}"
    first_cb_key = "inner.codebooks.0.codebook"
    first_cb = sd[first_cb_key]
    d_input = int(first_cb.shape[1])

    raw_K = cfg.model.K
    ks = [int(raw_K)] * int(cfg.model.D) if isinstance(raw_K, int) else [int(k) for k in raw_K]

    inner = RQVAE(
        d=d_input,
        D=int(cfg.model.D),
        K=ks,
        ema_decay=float(cfg.model.ema_decay),
        dead_code_threshold=float(cfg.model.dead_code_threshold),
        init_range=float(cfg.model.init_range),
        laplace_eps=float(cfg.model.laplace_eps),
    )

    tr_path = run_dir / "transform.npz"
    if tr_path.exists():
        whit = Whitening.load(tr_path)
    else:
        mean = sd["mean_buf"].cpu().numpy().astype(np.float64)
        A = sd["A_buf"].cpu().numpy().astype(np.float64)
        A_inv = sd["A_inv_buf"].cpu().numpy().astype(np.float64)
        mode = state.get("whitening_mode", "zca")
        whit = Whitening(
            mean=mean, A=A, A_inv=A_inv, mode=mode,
            eps=float(state.get("whitening_eps", 1e-5)),
            d=d_input,
        )

    model = WhitenedRQVAE(inner=inner, whitening=whit).to(device)
    model.load_state_dict(sd)
    model.eval()

    return LoadedQuantizer(
        kind="whitened",
        model=model,
        D=inner.D,
        Ks=list(inner.Ks),
        d=inner.d,
        whitening=whit,
        meta={
            "run_name": str(cfg.get("run_name", run_dir.name)),
            "source_run": str(cfg.source_run),
            "seed": int(cfg.trainer.seed),
            "whitening_mode": whit.mode,
        },
    )


def load_quantizer(run_dir: str | Path, device: torch.device | str = "cpu") -> LoadedQuantizer:
    """Load a base or whitened RQ-VAE from ``saved/<run>/``."""
    dev = torch.device(device) if not isinstance(device, torch.device) else device
    run_dir = Path(run_dir)
    assert run_dir.exists(), f"run not found: {run_dir}"
    assert (run_dir / "model_best.pth").exists(), f"model_best.pth missing in {run_dir}"
    state = torch.load(run_dir / "model_best.pth", map_location="cpu", weights_only=True)
    kind = _detect_kind(state)
    if kind == "whitened":
        return _load_whitened(run_dir, dev)
    return _load_base(run_dir, dev)


@torch.no_grad()
def reconstruct_codes(
    run_dir: str | Path,
    codes: np.ndarray | torch.Tensor,
    device: torch.device | str = "cpu",
) -> np.ndarray:
    """Reconstruct ``z_q`` in the original (input) space from codes."""
    loaded = load_quantizer(run_dir, device=device)
    dev = torch.device(device) if not isinstance(device, torch.device) else device
    if isinstance(codes, np.ndarray):
        c = torch.from_numpy(codes).to(dev)
    else:
        c = codes.to(dev)
    if loaded.kind == "whitened":
        assert isinstance(loaded.model, WhitenedRQVAE)
        z_q = loaded.model.reconstruct_input_space(c)
    else:
        assert isinstance(loaded.model, RQVAE)
        z_q = loaded.model.reconstruct(c)
    return z_q.cpu().numpy().astype(np.float32)
