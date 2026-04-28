from __future__ import annotations

from .preprocess import Whitening

__all__ = [
    "Whitening",
    "WhitenedRQVAE",
    "LoadedQuantizer",
    "load_quantizer",
    "reconstruct_codes",
]


def __getattr__(name: str):
    if name == "WhitenedRQVAE":
        from .whitened_model import WhitenedRQVAE

        return WhitenedRQVAE
    if name in {"LoadedQuantizer", "load_quantizer", "reconstruct_codes"}:
        from .whitened_io import LoadedQuantizer, load_quantizer, reconstruct_codes

        mapping = {
            "LoadedQuantizer": LoadedQuantizer,
            "load_quantizer": load_quantizer,
            "reconstruct_codes": reconstruct_codes,
        }
        return mapping[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
