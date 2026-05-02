"""FusionModel: frozen SASRec-ID backbone plus a trainable code head."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Literal

import torch
import torch.nn as nn

from ..sasrec.model import SASRec
from .code_source import LearnableHierarchicalCodes, PrecomputedVectors


CodeSource = LearnableHierarchicalCodes | PrecomputedVectors

FusionMode = Literal["residual_add", "film", "gated"]
_VALID_MODES: tuple[FusionMode, ...] = ("residual_add", "film", "gated")


class FusionModel(nn.Module):
    def __init__(
        self,
        sasrec: SASRec,
        code_source: CodeSource,
        freeze_sasrec: bool = True,
        warm_start: bool = True,
        fusion_mode: FusionMode = "residual_add",
    ) -> None:
        super().__init__()
        if fusion_mode not in _VALID_MODES:
            raise ValueError(
                f"fusion_mode must be one of {_VALID_MODES}, got {fusion_mode!r}"
            )
        self.sasrec = sasrec
        self.code_source = code_source
        self.d_model = sasrec.d_model
        self.d_code = int(code_source.d_code)
        self.fusion_mode: FusionMode = fusion_mode

        self.code_proj = nn.Linear(self.d_code, self.d_model)

        if fusion_mode == "film":
            self.film_scale = nn.Linear(self.d_code, self.d_model)
            self.film_shift = nn.Linear(self.d_code, self.d_model)
        elif fusion_mode == "gated":
            self.gate_proj = nn.Linear(self.d_model + self.d_code, self.d_model)

        if warm_start:
            with torch.no_grad():
                self.code_proj.weight.zero_()
                self.code_proj.bias.zero_()
                if fusion_mode == "film":
                    self.film_scale.weight.zero_()
                    self.film_scale.bias.zero_()
                    self.film_shift.weight.zero_()
                    self.film_shift.bias.zero_()

        if fusion_mode == "film":
            for p in self.code_proj.parameters():
                p.requires_grad_(False)

        if freeze_sasrec:
            for p in self.sasrec.parameters():
                p.requires_grad_(False)

    def train(self, mode: bool = True) -> "FusionModel":
        super().train(mode)
        self.sasrec.eval()
        return self

    def item_matrix(self) -> torch.Tensor:
        return self.sasrec.item_matrix()

    @property
    def item_encoder(self) -> nn.Module:
        return self.sasrec.item_encoder

    def code_head_parameters(self) -> Iterator[nn.Parameter]:
        """Unified accessor to all trainable parameters of the head."""
        yield from self.code_proj.parameters()
        if self.fusion_mode == "film":
            yield from self.film_scale.parameters()
            yield from self.film_shift.parameters()
        elif self.fusion_mode == "gated":
            yield from self.gate_proj.parameters()

    def forward(
        self,
        items_flat: torch.Tensor,
        lengths: torch.Tensor,
        code_input: torch.Tensor,
        level_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(fused_hidden (B, L, d_model), mask (B, L))``."""
        h, mask = self.sasrec(items_flat, lengths)

        if isinstance(self.code_source, LearnableHierarchicalCodes) and level_mask is not None:
            code_vec = self.code_source(code_input, level_mask=level_mask)
        else:
            code_vec = self.code_source(code_input)

        if self.fusion_mode == "residual_add":
            contrib = self.code_proj(code_vec).unsqueeze(1)
            fused = h + contrib
        elif self.fusion_mode == "film":
            scale = self.film_scale(code_vec).unsqueeze(1)
            shift = self.film_shift(code_vec).unsqueeze(1)
            fused = h * (1.0 + scale) + shift
        else:
            code_broadcast = code_vec.unsqueeze(1).expand(h.shape[0], h.shape[1], -1)
            gate = torch.sigmoid(self.gate_proj(torch.cat([h, code_broadcast], dim=-1)))
            contrib = self.code_proj(code_vec).unsqueeze(1)
            fused = h + gate * contrib

        return fused, mask
