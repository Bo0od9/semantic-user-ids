"""Replica of the TIGER-style RQ-VAE for item-side semantic IDs."""

from __future__ import annotations

__all__ = [
    "MLP",
    "Quantize",
    "QuantizeForwardMode",
    "TigerRQVAE",
    "TigerRQVAEOutput",
]


def __getattr__(name: str):
    if name in {"MLP"}:
        from .encoder import MLP

        return MLP
    if name in {"Quantize", "QuantizeForwardMode"}:
        from .quantize import Quantize, QuantizeForwardMode

        mapping = {"Quantize": Quantize, "QuantizeForwardMode": QuantizeForwardMode}
        return mapping[name]
    if name in {"TigerRQVAE", "TigerRQVAEOutput"}:
        from .tiger_rqvae import TigerRQVAE, TigerRQVAEOutput

        mapping = {"TigerRQVAE": TigerRQVAE, "TigerRQVAEOutput": TigerRQVAEOutput}
        return mapping[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
