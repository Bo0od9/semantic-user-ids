"""Weak baseline models + semantic user codes."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..sasrec.model import TrainableItemEncoder, create_masked_tensor


CodeKind = Literal["none", "learnable", "concat", "prefix_tokens", "content_vector"]


class _LearnableCodeSum(nn.Module):
    """``code_emb = Σ_d E_d[c_d]`` (D × K × d_code tables, sum-of-lookups)."""

    def __init__(self, D: int, K: int, d_code: int, init_range: float = 0.02) -> None:
        super().__init__()
        self.D = int(D)
        self.K = int(K)
        self.d_code = int(d_code)
        self.tables = nn.ModuleList(
            [nn.Embedding(K, d_code) for _ in range(D)]
        )
        for emb in self.tables:
            nn.init.trunc_normal_(
                emb.weight, std=init_range, a=-2 * init_range, b=2 * init_range
            )

    def forward(self, codes: torch.Tensor) -> torch.Tensor:
        assert codes.dim() == 2 and codes.shape[-1] == self.D
        out = codes.new_zeros(codes.shape[0], self.d_code, dtype=torch.float32)
        for d in range(self.D):
            out = out + self.tables[d](codes[:, d])
        return out


class _LearnablePrefixSum(nn.Module):
    """``code_emb = Σ_l E_prefix_l[encoded_l]`` (Sprint 6 prefix tokens)."""

    def __init__(
        self,
        D: int,
        K_per_level: Sequence[int],
        d_code: int,
        init_range: float = 0.02,
    ) -> None:
        super().__init__()
        K_per_level = tuple(int(k) for k in K_per_level)
        if len(K_per_level) != D:
            raise ValueError(
                f"K_per_level length {len(K_per_level)} != D={D}"
            )
        if any(k < 2 for k in K_per_level):
            raise ValueError(
                f"K_per_level must be ≥ 2 per level (1 for OOV + ≥1 observed); "
                f"got {K_per_level}"
            )
        self.D = int(D)
        self.K_per_level = K_per_level
        self.d_code = int(d_code)
        self.tables = nn.ModuleList(
            [nn.Embedding(k, d_code) for k in K_per_level]
        )
        for emb in self.tables:
            nn.init.trunc_normal_(
                emb.weight, std=init_range, a=-2 * init_range, b=2 * init_range
            )

    def forward(self, codes: torch.Tensor) -> torch.Tensor:
        assert codes.dim() == 2 and codes.shape[-1] == self.D, (
            f"codes shape {tuple(codes.shape)} does not match D={self.D}"
        )
        out = codes.new_zeros(codes.shape[0], self.d_code, dtype=torch.float32)
        for d in range(self.D):
            out = out + self.tables[d](codes[:, d])
        return out


class _LearnableCodeConcat(nn.Module):
    """``code_emb = concat(E_1[c_1], …, E_D[c_D])`` of total dim ``D*d_code``."""

    def __init__(self, D: int, K: int, d_code: int, init_range: float = 0.02) -> None:
        super().__init__()
        self.D = int(D)
        self.K = int(K)
        self.d_code = int(d_code)
        self.out_dim = self.D * self.d_code
        self.tables = nn.ModuleList(
            [nn.Embedding(K, d_code) for _ in range(D)]
        )
        for emb in self.tables:
            nn.init.trunc_normal_(
                emb.weight, std=init_range, a=-2 * init_range, b=2 * init_range
            )

    def forward(self, codes: torch.Tensor) -> torch.Tensor:
        assert codes.dim() == 2 and codes.shape[-1] == self.D
        parts = [self.tables[d](codes[:, d]) for d in range(self.D)]
        return torch.cat(parts, dim=-1)


class _NullCodeSource(nn.Module):
    """``code_emb = zeros(B, d_code)`` for ``code_kind=none``."""

    def __init__(self, d_code: int) -> None:
        super().__init__()
        self.d_code = int(d_code)

    def forward(self, codes: torch.Tensor) -> torch.Tensor:
        B = codes.shape[0]
        return codes.new_zeros(B, self.d_code, dtype=torch.float32)


class _ContentVectorSource(nn.Module):
    """``code_emb = W · z_content + b`` — un-quantized continuous user features."""

    def __init__(self, d_content: int, d_out: int, init_range: float = 0.02) -> None:
        super().__init__()
        self.d_content = int(d_content)
        self.d_out = int(d_out)
        self.proj = nn.Linear(self.d_content, self.d_out, bias=True)
        nn.init.trunc_normal_(
            self.proj.weight, std=init_range, a=-2 * init_range, b=2 * init_range
        )
        nn.init.zeros_(self.proj.bias)

    def forward(self, codes: torch.Tensor) -> torch.Tensor:
        assert codes.dim() == 2 and codes.shape[-1] == self.d_content, (
            f"content_vector codes must be (B, {self.d_content}); "
            f"got {tuple(codes.shape)}"
        )
        return self.proj(codes.to(self.proj.weight.dtype))


def _make_code_source(
    kind: CodeKind,
    D: int,
    K: int,
    d_code: int,
    *,
    K_per_level: Sequence[int] | None = None,
    d_content: int | None = None,
) -> tuple[nn.Module, int]:
    """Return ``(module, emitted_dim)``."""
    if kind == "none":
        m: nn.Module = _NullCodeSource(d_code)
        return m, d_code
    if kind == "learnable":
        m = _LearnableCodeSum(D=D, K=K, d_code=d_code)
        return m, d_code
    if kind == "concat":
        concat_m = _LearnableCodeConcat(D=D, K=K, d_code=d_code)
        return concat_m, concat_m.out_dim
    if kind == "prefix_tokens":
        if K_per_level is None:
            raise ValueError(
                "code_kind='prefix_tokens' requires K_per_level (per-level "
                "vocab sizes from src.semantic_ids.prefix_tokens)"
            )
        m = _LearnablePrefixSum(D=D, K_per_level=K_per_level, d_code=d_code)
        return m, d_code
    if kind == "content_vector":
        if d_content is None:
            raise ValueError(
                "code_kind='content_vector' requires d_content (size of the "
                "frozen SASRec-Content user vector z_u^content)"
            )
        m = _ContentVectorSource(d_content=d_content, d_out=d_code)
        return m, d_code
    raise ValueError(f"Unknown code kind {kind!r}")




class _UserEmbTable(nn.Module):
    def __init__(self, n_users: int, d_model: int, init_range: float = 0.02) -> None:
        super().__init__()
        self.n_users = n_users
        self.d_model = d_model
        self.emb = nn.Embedding(n_users, d_model)
        nn.init.trunc_normal_(
            self.emb.weight, std=init_range, a=-2 * init_range, b=2 * init_range
        )

    def forward(self, user_idx: torch.Tensor) -> torch.Tensor:
        return self.emb(user_idx)


class BPRMFModel(nn.Module):
    """BPR-MF: ``score(u, i) = (user_emb[u] + code_emb(u)) · item_emb[i]``."""

    def __init__(
        self,
        n_items: int,
        n_users: int,
        d_model: int,
        code_kind: CodeKind = "none",
        code_D: int = 3,
        code_K: int = 1024,
        code_K_per_level: Sequence[int] | None = None,
        d_content: int | None = None,
        init_range: float = 0.02,
    ) -> None:
        super().__init__()
        assert code_kind in ("none", "learnable", "prefix_tokens", "content_vector")
        self.d_model = d_model
        self.n_items = n_items
        self.item_encoder = TrainableItemEncoder(
            n_items=n_items, d_model=d_model, init_range=init_range
        )
        self.user_embed = _UserEmbTable(n_users, d_model, init_range=init_range)
        self.code_source, code_dim = _make_code_source(
            code_kind, D=code_D, K=code_K, d_code=d_model,
            K_per_level=code_K_per_level, d_content=d_content,
        )
        assert code_dim == d_model

    def user_vec(self, user_idx: torch.Tensor, codes: torch.Tensor) -> torch.Tensor:
        return self.user_embed(user_idx) + self.code_source(codes)

    def item_matrix(self) -> torch.Tensor:
        return self.item_encoder.item_matrix()

    def forward(
        self,
        items: torch.Tensor,
        lengths: torch.Tensor,
        user_idx: torch.Tensor,
        codes: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        _, mask = create_masked_tensor(items, lengths)
        z_user = self.user_vec(user_idx, codes)
        hidden = z_user.unsqueeze(1).expand(-1, mask.shape[1], -1)
        return hidden, mask


class FPMCModel(nn.Module):
    """FPMC: ``z_user(t) = user_emb[u] + code_emb + item_emb[items[t]]``."""

    def __init__(
        self,
        n_items: int,
        n_users: int,
        d_model: int,
        code_kind: CodeKind = "none",
        code_D: int = 3,
        code_K: int = 1024,
        code_K_per_level: Sequence[int] | None = None,
        d_content: int | None = None,
        init_range: float = 0.02,
    ) -> None:
        super().__init__()
        assert code_kind in ("none", "learnable", "prefix_tokens", "content_vector")
        self.d_model = d_model
        self.n_items = n_items
        self.item_encoder = TrainableItemEncoder(
            n_items=n_items, d_model=d_model, init_range=init_range
        )
        self.prev_item_encoder = TrainableItemEncoder(
            n_items=n_items, d_model=d_model, init_range=init_range
        )
        self.user_embed = _UserEmbTable(n_users, d_model, init_range=init_range)
        self.code_source, _ = _make_code_source(
            code_kind, D=code_D, K=code_K, d_code=d_model,
            K_per_level=code_K_per_level, d_content=d_content,
        )

    def item_matrix(self) -> torch.Tensor:
        return self.item_encoder.item_matrix()

    def forward(
        self,
        items: torch.Tensor,
        lengths: torch.Tensor,
        user_idx: torch.Tensor,
        codes: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        items_padded, mask = create_masked_tensor(items, lengths)
        z_user = self.user_embed(user_idx) + self.code_source(codes)
        prev = self.prev_item_encoder(items_padded)
        hidden = z_user.unsqueeze(1) + prev
        return hidden, mask

    @torch.no_grad()
    def user_vec_for_eval(
        self,
        items: torch.Tensor,
        lengths: torch.Tensor,
        user_idx: torch.Tensor,
        codes: torch.Tensor,
    ) -> torch.Tensor:
        items_padded, mask = create_masked_tensor(items, lengths)
        z_user = self.user_embed(user_idx) + self.code_source(codes)
        prev = self.prev_item_encoder(items_padded)
        last_idx = (lengths - 1).clamp(min=0)
        batch_idx = torch.arange(items_padded.shape[0], device=items.device)
        prev_last = prev[batch_idx, last_idx]
        return z_user + prev_last


class TwoTowerModel(nn.Module):
    """Two-tower MF: user tower over (user_emb + code_emb), item tower over item_emb."""

    def __init__(
        self,
        n_items: int,
        n_users: int,
        d_model: int,
        hidden_sizes: Sequence[int] = (128,),
        code_kind: CodeKind = "none",
        code_D: int = 3,
        code_K: int = 1024,
        code_K_per_level: Sequence[int] | None = None,
        d_content: int | None = None,
        init_range: float = 0.02,
    ) -> None:
        super().__init__()
        assert code_kind in ("none", "learnable", "prefix_tokens", "content_vector")
        self.d_model = d_model
        self.n_items = n_items
        self.user_embed = _UserEmbTable(n_users, d_model, init_range=init_range)
        self.code_source, _ = _make_code_source(
            code_kind, D=code_D, K=code_K, d_code=d_model,
            K_per_level=code_K_per_level, d_content=d_content,
        )
        self._raw_item_encoder = TrainableItemEncoder(
            n_items=n_items, d_model=d_model, init_range=init_range
        )

        self.user_tower = _build_mlp(d_model, hidden_sizes, d_model)
        self.item_tower = _build_mlp(d_model, hidden_sizes, d_model)

        self._wrapped_item_encoder = _ItemTowerEncoder(
            self._raw_item_encoder, self.item_tower, l2_norm=False
        )

    @property
    def item_encoder(self) -> nn.Module:
        return self._wrapped_item_encoder

    def item_matrix(self) -> torch.Tensor:
        return self.item_tower(self._raw_item_encoder.item_matrix())

    def forward(
        self,
        items: torch.Tensor,
        lengths: torch.Tensor,
        user_idx: torch.Tensor,
        codes: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        _, mask = create_masked_tensor(items, lengths)
        z_user = self.user_tower(
            self.user_embed(user_idx) + self.code_source(codes)
        )
        hidden = z_user.unsqueeze(1).expand(-1, mask.shape[1], -1)
        return hidden, mask

    @torch.no_grad()
    def user_vec_for_eval(
        self,
        items: torch.Tensor,
        lengths: torch.Tensor,
        user_idx: torch.Tensor,
        codes: torch.Tensor,
    ) -> torch.Tensor:
        return self.user_tower(self.user_embed(user_idx) + self.code_source(codes))


class MLPRankerModel(nn.Module):
    """Deeper two-tower MLP ranker. Same dot-product scoring."""

    def __init__(
        self,
        n_items: int,
        n_users: int,
        d_model: int,
        hidden_sizes: Sequence[int] = (256, 128),
        code_kind: CodeKind = "none",
        code_D: int = 3,
        code_K: int = 1024,
        code_K_per_level: Sequence[int] | None = None,
        d_content: int | None = None,
        init_range: float = 0.02,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_items = n_items
        self.user_embed = _UserEmbTable(n_users, d_model, init_range=init_range)
        self.code_source, code_out_dim = _make_code_source(
            code_kind, D=code_D, K=code_K, d_code=d_model,
            K_per_level=code_K_per_level, d_content=d_content,
        )
        self.code_kind = code_kind

        user_in = d_model + (code_out_dim if code_kind == "concat" else 0)
        self.user_tower = _build_mlp(user_in, hidden_sizes, d_model)

        self._raw_item_encoder = TrainableItemEncoder(
            n_items=n_items, d_model=d_model, init_range=init_range
        )
        self.item_tower = _build_mlp(d_model, hidden_sizes, d_model)
        self._wrapped_item_encoder = _ItemTowerEncoder(
            self._raw_item_encoder, self.item_tower, l2_norm=False
        )

    @property
    def item_encoder(self) -> nn.Module:
        return self._wrapped_item_encoder

    def _user_feat(self, user_idx: torch.Tensor, codes: torch.Tensor) -> torch.Tensor:
        u = self.user_embed(user_idx)
        c = self.code_source(codes)
        if self.code_kind == "concat":
            return torch.cat([u, c], dim=-1)
        return u + c

    def item_matrix(self) -> torch.Tensor:
        return self.item_tower(self._raw_item_encoder.item_matrix())

    def forward(
        self,
        items: torch.Tensor,
        lengths: torch.Tensor,
        user_idx: torch.Tensor,
        codes: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        _, mask = create_masked_tensor(items, lengths)
        z_user = self.user_tower(self._user_feat(user_idx, codes))
        hidden = z_user.unsqueeze(1).expand(-1, mask.shape[1], -1)
        return hidden, mask

    @torch.no_grad()
    def user_vec_for_eval(
        self,
        items: torch.Tensor,
        lengths: torch.Tensor,
        user_idx: torch.Tensor,
        codes: torch.Tensor,
    ) -> torch.Tensor:
        return self.user_tower(self._user_feat(user_idx, codes))




class NeuMFModel(nn.Module):
    """NeuMF = GMF branch + MLP branch, concatenated → Linear → scalar logit."""

    def __init__(
        self,
        n_items: int,
        n_users: int,
        d_model: int,
        mlp_hidden: Sequence[int] = (256, 128, 64),
        code_kind: CodeKind = "none",
        code_D: int = 3,
        code_K: int = 1024,
        code_K_per_level: Sequence[int] | None = None,
        d_content: int | None = None,
        init_range: float = 0.02,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_items = n_items
        self.user_gmf = _UserEmbTable(n_users, d_model, init_range=init_range)
        self.item_gmf = TrainableItemEncoder(
            n_items=n_items, d_model=d_model, init_range=init_range
        )
        self.user_mlp = _UserEmbTable(n_users, d_model, init_range=init_range)
        self.item_mlp = TrainableItemEncoder(
            n_items=n_items, d_model=d_model, init_range=init_range
        )
        self.code_source, code_out_dim = _make_code_source(
            code_kind, D=code_D, K=code_K, d_code=d_model,
            K_per_level=code_K_per_level, d_content=d_content,
        )

        mlp_in = d_model + d_model + code_out_dim
        self.mlp = _build_mlp(mlp_in, mlp_hidden, mlp_hidden[-1] if mlp_hidden else mlp_in)
        mlp_out_dim = mlp_hidden[-1] if mlp_hidden else mlp_in
        self.head = nn.Linear(d_model + mlp_out_dim, 1)
        nn.init.trunc_normal_(self.head.weight, std=init_range, a=-2 * init_range, b=2 * init_range)
        nn.init.zeros_(self.head.bias)

    def score(
        self,
        user_idx: torch.Tensor,
        item_ids: torch.Tensor,
        codes: torch.Tensor,
    ) -> torch.Tensor:
        """Return ``(B, M)`` scalar logits for each (user, item) pair."""
        if item_ids.dim() == 1:
            item_ids = item_ids.unsqueeze(-1)
        B, M = item_ids.shape

        u_g = self.user_gmf(user_idx)
        u_m = self.user_mlp(user_idx)
        c = self.code_source(codes)

        i_g = self.item_gmf(item_ids.reshape(-1)).view(B, M, -1)
        i_m = self.item_mlp(item_ids.reshape(-1)).view(B, M, -1)

        gmf = u_g.unsqueeze(1) * i_g

        u_m_e = u_m.unsqueeze(1).expand(-1, M, -1)
        c_e = c.unsqueeze(1).expand(-1, M, -1)
        mlp_in = torch.cat([u_m_e, i_m, c_e], dim=-1)
        mlp_out = self.mlp(mlp_in)

        concat = torch.cat([gmf, mlp_out], dim=-1)
        logits = self.head(concat).squeeze(-1)
        return logits




class SASRecGatedPrefixModel(nn.Module):
    """SASRec backbone + per-user gated prefix branch."""

    def __init__(
        self,
        n_items: int,
        n_users: int,
        d_model: int,
        code_kind: CodeKind = "prefix_tokens",
        code_D: int = 3,
        code_K: int = 1024,
        code_K_per_level: Sequence[int] | None = None,
        d_content: int | None = None,
        sasrec_n_heads: int = 2,
        sasrec_n_layers: int = 2,
        sasrec_max_seq_len: int = 200,
        sasrec_dropout: float = 0.2,
        init_range: float = 0.02,
    ) -> None:
        super().__init__()
        from ..sasrec.model import SASRec

        self.d_model = d_model
        self.n_items = n_items
        self.sasrec = SASRec(
            n_items=n_items,
            max_seq_len=sasrec_max_seq_len,
            d_model=d_model,
            n_heads=sasrec_n_heads,
            n_layers=sasrec_n_layers,
            item_source="trainable",
            dropout=sasrec_dropout,
            init_range=init_range,
        )
        self.code_source, code_dim = _make_code_source(
            code_kind,
            D=code_D,
            K=code_K,
            d_code=d_model,
            K_per_level=code_K_per_level,
            d_content=d_content,
        )
        assert code_dim == d_model, (
            f"code_dim {code_dim} must equal d_model {d_model} for the "
            "additive gate; concat is not supported in this branch."
        )
        self.user_gate = nn.Embedding(n_users, 1)
        nn.init.zeros_(self.user_gate.weight)

    @property
    def item_encoder(self) -> nn.Module:
        return self.sasrec.item_encoder

    def item_matrix(self) -> torch.Tensor:
        return self.sasrec.item_matrix()

    def forward(
        self,
        items: torch.Tensor,
        lengths: torch.Tensor,
        user_idx: torch.Tensor,
        codes: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        h_id, mask = self.sasrec(items, lengths)
        z_prefix = self.code_source(codes)
        gate = torch.sigmoid(self.user_gate(user_idx))
        h_final = h_id + gate.unsqueeze(1) * z_prefix.unsqueeze(1)
        h_final = h_final * mask.unsqueeze(-1).to(h_final.dtype)
        return h_final, mask

    @torch.no_grad()
    def gate_summary(self) -> dict[str, float]:
        """Diagnostic: distribution of per-user gate values after sigmoid."""
        sig = torch.sigmoid(self.user_gate.weight.detach()).reshape(-1)
        if sig.numel() == 0:
            return {"mean": 0.0, "std": 0.0, "p10": 0.0, "p50": 0.0, "p90": 0.0}
        return {
            "mean": float(sig.mean().item()),
            "std": float(sig.std().item()),
            "p10": float(torch.quantile(sig, 0.10).item()),
            "p50": float(torch.quantile(sig, 0.50).item()),
            "p90": float(torch.quantile(sig, 0.90).item()),
        }




def _build_mlp(in_dim: int, hidden: Sequence[int], out_dim: int) -> nn.Module:
    layers: list[nn.Module] = []
    prev = in_dim
    for h in hidden:
        layers.append(nn.Linear(prev, h))
        layers.append(nn.ReLU(inplace=True))
        prev = h
    layers.append(nn.Linear(prev, out_dim))
    return nn.Sequential(*layers)


class _ItemTowerEncoder(nn.Module):
    """Wraps ``(item_embedding → item_tower)`` so the sampled-softmax loss"""

    def __init__(
        self,
        raw_encoder: TrainableItemEncoder,
        item_tower: nn.Module,
        l2_norm: bool = False,
    ) -> None:
        super().__init__()
        self._raw = raw_encoder
        self._tower = item_tower
        self._l2 = l2_norm

    def forward(self, dense_ids: torch.Tensor) -> torch.Tensor:
        z = self._tower(self._raw(dense_ids))
        if self._l2:
            z = F.normalize(z, dim=-1)
        return z

    def item_matrix(self) -> torch.Tensor:
        z = self._tower(self._raw.item_matrix())
        if self._l2:
            z = F.normalize(z, dim=-1)
        return z




def build_model(
    name: str,
    n_items: int,
    n_users: int,
    d_model: int,
    code_kind: CodeKind,
    code_D: int,
    code_K: int,
    code_K_per_level: Sequence[int] | None = None,
    d_content: int | None = None,
) -> nn.Module:
    name = name.lower()
    common = dict(
        n_items=n_items,
        n_users=n_users,
        d_model=d_model,
        code_kind=code_kind,
        code_D=code_D,
        code_K=code_K,
        code_K_per_level=code_K_per_level,
        d_content=d_content,
    )
    if name == "bprmf":
        return BPRMFModel(**common)
    if name == "fpmc":
        return FPMCModel(**common)
    if name == "twotower":
        return TwoTowerModel(**common)
    if name == "mlpranker":
        return MLPRankerModel(**common)
    if name == "neumf":
        return NeuMFModel(**common)
    if name == "sasrec_gated_prefix":
        return SASRecGatedPrefixModel(**common)
    raise ValueError(f"Unknown model name {name!r}")
