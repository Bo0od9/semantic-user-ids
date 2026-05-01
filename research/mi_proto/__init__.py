"""Multi-interest prototype-based semantic user IDs (MI-PROTO-RQ)."""

from .model import MIProtoQuantizer, MIProtoConfig
from .trainer import fit_mi_proto, MIProtoFitResult
from .extract import build_user_interests, encode_users

__all__ = [
    "MIProtoQuantizer",
    "MIProtoConfig",
    "fit_mi_proto",
    "MIProtoFitResult",
    "build_user_interests",
    "encode_users",
]
