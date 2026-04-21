"""SASRec encoder for sequential recommendation."""

from __future__ import annotations

from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F


def create_masked_tensor(
    data: torch.Tensor,
    lengths: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack a flat concatenation of variable-length sequences into a padded tensor."""
    batch_size = lengths.shape[0]
    max_seq_len = int(lengths.max().item())
    device = data.device

    if data.dim() == 1:
        padded = torch.zeros(batch_size, max_seq_len, dtype=data.dtype, device=device)
    else:
        padded = torch.zeros(batch_size, max_seq_len, *data.shape[1:], dtype=data.dtype, device=device)

    mask = torch.arange(max_seq_len, device=lengths.device)[None] < lengths[:, None]
    padded[mask] = data
    return padded, mask


class TrainableItemEncoder(nn.Module):
    """Classical SASRec: learnable item embedding table (plan §1.1)."""

    def __init__(self, n_items: int, d_model: int, init_range: float = 0.02) -> None:
        super().__init__()
        self.n_items = n_items
        self.d_model = d_model
        self.emb = nn.Embedding(n_items + 1, d_model, padding_idx=0)
        nn.init.trunc_normal_(
            self.emb.weight, std=init_range, a=-2 * init_range, b=2 * init_range
        )
        with torch.no_grad():
            self.emb.weight[0].zero_()

    def forward(self, dense_ids: torch.Tensor) -> torch.Tensor:
        return self.emb(dense_ids + 1)

    def item_matrix(self) -> torch.Tensor:
        return self.emb.weight[1:]


class PretrainedItemEncoder(nn.Module):
    """SASRec-Content: frozen audio embedding + trainable linear projection (plan §1.2)."""

    def __init__(
        self,
        audio_embeddings: torch.Tensor,
        d_model: int,
        init_range: float = 0.02,
    ) -> None:
        super().__init__()
        assert audio_embeddings.dim() == 2, "audio_embeddings must be (n_items, audio_dim)"
        n_items, audio_dim = audio_embeddings.shape
        self.n_items = n_items
        self.audio_dim = audio_dim
        self.d_model = d_model

        padded = torch.zeros(n_items + 1, audio_dim, dtype=audio_embeddings.dtype)
        padded[1:] = audio_embeddings
        self.audio_emb = nn.Embedding.from_pretrained(padded, freeze=True, padding_idx=0)

        self.proj = nn.Linear(audio_dim, d_model, bias=True)
        nn.init.trunc_normal_(
            self.proj.weight, std=init_range, a=-2 * init_range, b=2 * init_range
        )
        nn.init.zeros_(self.proj.bias)

    def forward(self, dense_ids: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.proj(self.audio_emb(dense_ids + 1)), dim=-1)

    def item_matrix(self) -> torch.Tensor:
        raw = self.proj(self.audio_emb.weight[1:])
        return F.normalize(raw, dim=-1)


class SASRec(nn.Module):
    """SASRec encoder parameterised by item source."""

    def __init__(
        self,
        n_items: int,
        max_seq_len: int,
        d_model: int,
        n_heads: int,
        n_layers: int,
        item_source: Literal["trainable", "pretrained"] = "trainable",
        audio_embeddings: torch.Tensor | None = None,
        dim_feedforward: int | None = None,
        dropout: float = 0.2,
        layer_norm_eps: float = 1e-9,
        init_range: float = 0.02,
    ) -> None:
        super().__init__()
        self.n_items = n_items
        self.max_seq_len = max_seq_len
        self.d_model = d_model
        self.item_source = item_source

        if item_source == "trainable":
            assert audio_embeddings is None
            self.item_encoder: nn.Module = TrainableItemEncoder(n_items, d_model, init_range)
        elif item_source == "pretrained":
            assert audio_embeddings is not None, "audio_embeddings required for pretrained mode"
            assert audio_embeddings.shape[0] == n_items
            self.item_encoder = PretrainedItemEncoder(audio_embeddings, d_model, init_range)
        else:
            raise ValueError(f"Unknown item_source {item_source!r}")

        self.pos_emb = nn.Embedding(max_seq_len, d_model)
        nn.init.trunc_normal_(
            self.pos_emb.weight, std=init_range, a=-2 * init_range, b=2 * init_range
        )

        self.layer_norm = nn.LayerNorm(d_model, eps=layer_norm_eps)
        self.dropout = nn.Dropout(dropout)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=dim_feedforward or 4 * d_model,
            dropout=dropout,
            activation="gelu",
            layer_norm_eps=layer_norm_eps,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            encoder_layer, num_layers=n_layers, enable_nested_tensor=False
        )

        causal_full = torch.triu(
            torch.ones(max_seq_len, max_seq_len, dtype=torch.bool), diagonal=1
        )
        self.register_buffer("_causal_mask_full", causal_full, persistent=False)

        self._init_transformer_weights(init_range)

    @torch.no_grad()
    def _init_transformer_weights(self, init_range: float) -> None:
        for name, param in self.encoder.named_parameters():
            if "weight" in name:
                if "norm" in name:
                    nn.init.ones_(param)
                else:
                    nn.init.trunc_normal_(
                        param, std=init_range, a=-2 * init_range, b=2 * init_range
                    )
            elif "bias" in name:
                nn.init.zeros_(param)

    def item_matrix(self) -> torch.Tensor:
        """Return the scoring I-matrix, shape ``(n_items, d_model)``."""
        return self.item_encoder.item_matrix()

    def _encode(
        self,
        items_flat: torch.Tensor,
        lengths: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Core encoder: flat items + lengths → padded hidden states + mask."""
        item_emb = self.item_encoder(items_flat)
        item_emb_padded, mask = create_masked_tensor(item_emb, lengths)

        seq_len = mask.shape[1]
        device = mask.device

        arange_l = torch.arange(seq_len, device=device)
        pos_indices = (lengths[:, None] - 1 - arange_l[None]).clamp(min=0)
        pos_emb_padded = self.pos_emb(pos_indices) * mask.unsqueeze(-1)

        x = item_emb_padded + pos_emb_padded
        x = self.layer_norm(x)
        x = self.dropout(x)
        x = x.masked_fill(~mask.unsqueeze(-1), 0.0)

        causal_mask = self._causal_mask_full[:seq_len, :seq_len]
        x = self.encoder(
            src=x,
            mask=causal_mask,
            src_key_padding_mask=~mask,
            is_causal=True,
        )
        return x, mask

    def forward(
        self,
        items_flat: torch.Tensor,
        lengths: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(hidden_states (B, L, d_model), mask (B, L))``."""
        return self._encode(items_flat, lengths)

    @torch.no_grad()
    def encode_full_history(
        self,
        items_flat: torch.Tensor,
        lengths: torch.Tensor,
        pooling: Literal["last", "mean"] = "last",
    ) -> torch.Tensor:
        """A2 frozen user state."""
        was_training = self.training
        self.eval()
        try:
            x, mask = self._encode(items_flat, lengths)
            batch_size, seq_len, d_model = x.shape

            if pooling == "last":
                last_idx = (lengths - 1).clamp(min=0)
                batch_idx = torch.arange(batch_size, device=x.device)
                z_u = x[batch_idx, last_idx]
            elif pooling == "mean":
                m = mask.unsqueeze(-1).to(x.dtype)
                summed = (x * m).sum(dim=1)
                denom = lengths.clamp(min=1).to(x.dtype).unsqueeze(-1)
                z_u = summed / denom
            else:
                raise ValueError(f"Unknown pooling {pooling!r}; expected 'last' or 'mean'")

            empty = lengths == 0
            if empty.any():
                z_u[empty] = 0.0
            return z_u
        finally:
            if was_training:
                self.train()
