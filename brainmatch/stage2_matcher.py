"""Stage 2: Protocol-agnostic 3-layer bidirectional linear transformer matcher."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from brainmatch.blocks import ConvNeXtBlock3D, groups_for
from brainmatch.ops import resize_label


@dataclass
class MatcherOutput:
    """Outputs produced by Stage-2 bidirectional support-query matching."""

    enhanced_query_features: torch.Tensor
    decoded_query_feature: torch.Tensor
    support_value_feature: torch.Tensor
    warped_label_feature: torch.Tensor


class KernelizedLinearAttention(nn.Module):
    """O(N d^2) kernelized linear attention with feature map psi(x) = ELU(x) + 1 in FP32."""

    def __init__(self, dim: int, num_heads: int = 8, qkv_bias: bool = True) -> None:
        super().__init__()
        self.dim = int(dim)
        self.num_heads = int(num_heads)
        if self.dim % self.num_heads != 0:
            raise ValueError(f"dim ({self.dim}) must be divisible by num_heads ({self.num_heads}).")
        self.head_dim = self.dim // self.num_heads
        self.q_proj = nn.Linear(self.dim, self.dim, bias=qkv_bias)
        self.k_proj = nn.Linear(self.dim, self.dim, bias=qkv_bias)
        self.v_proj = nn.Linear(self.dim, self.dim, bias=qkv_bias)
        self.out_proj = nn.Linear(self.dim, self.dim)

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        output_dtype = q.dtype
        batch, query_tokens, channels = q.shape
        _, key_tokens, _ = k.shape
        with torch.amp.autocast(q.device.type, enabled=False):
            q_h = self.q_proj(q.float()).reshape(batch, query_tokens, self.num_heads, self.head_dim).transpose(1, 2)
            k_h = self.k_proj(k.float()).reshape(batch, key_tokens, self.num_heads, self.head_dim).transpose(1, 2)
            v_h = self.v_proj(v.float()).reshape(batch, key_tokens, self.num_heads, self.head_dim).transpose(1, 2)
            q_phi = F.elu(q_h) + 1.0
            k_phi = F.elu(k_h) + 1.0
            kv = torch.matmul(k_phi.transpose(-2, -1), v_h)
            k_sum = k_phi.sum(dim=-2, keepdim=True).transpose(-2, -1)
            denom = torch.matmul(q_phi, k_sum).clamp_min(1e-5)
            out = torch.matmul(q_phi, kv) / denom
            out = out.transpose(1, 2).reshape(batch, query_tokens, channels)
            out = self.out_proj(out)
        return out.to(dtype=output_dtype)


class BidirectionalLinearTransformerLayer(nn.Module):
    """Pre-LayerNorm bidirectional linear transformer block.

    Updates the query stream (Self-Attn -> Q-to-S Cross-Attn -> MLP) followed by a damped
    support-stream update (residual scale 0.10: Self-Attn -> S-to-Q Cross-Attn -> MLP).
    """

    def __init__(
        self,
        dim: int = 192,
        num_heads: int = 8,
        mlp_ratio: float = 2.0,
        dropout: float = 0.0,
        *,
        two_way_scale: float = 0.10,
    ) -> None:
        super().__init__()
        self.two_way_scale = float(two_way_scale)
        hidden = int(dim * mlp_ratio)

        self.norm1 = nn.LayerNorm(dim)
        self.self_attn = KernelizedLinearAttention(dim, num_heads=num_heads)
        self.norm2 = nn.LayerNorm(dim)
        self.cross_attn = KernelizedLinearAttention(dim, num_heads=num_heads)
        self.norm3 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.Linear(hidden, dim),
            nn.Dropout(float(dropout)),
        )

        self.s_norm1 = nn.LayerNorm(dim)
        self.s_self_attn = KernelizedLinearAttention(dim, num_heads=num_heads)
        self.s_norm2 = nn.LayerNorm(dim)
        self.s_cross_attn = KernelizedLinearAttention(dim, num_heads=num_heads)
        self.s_norm3 = nn.LayerNorm(dim)
        self.s_mlp = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.Linear(hidden, dim),
            nn.Dropout(float(dropout)),
        )

    def forward(self, query_tokens: torch.Tensor, support_memory: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        q_norm = self.norm1(query_tokens)
        query_tokens = query_tokens + self.self_attn(q_norm, q_norm, q_norm)
        query_tokens = query_tokens + self.cross_attn(
            self.norm2(query_tokens),
            self.norm2(support_memory),
            self.norm2(support_memory),
        )
        query_tokens = query_tokens + self.mlp(self.norm3(query_tokens))

        scale = self.two_way_scale
        s_norm = self.s_norm1(support_memory)
        support_memory = support_memory + scale * self.s_self_attn(s_norm, s_norm, s_norm)
        support_memory = support_memory + scale * self.s_cross_attn(
            self.s_norm2(support_memory),
            self.s_norm2(query_tokens),
            self.s_norm2(query_tokens),
        )
        support_memory = support_memory + scale * self.s_mlp(self.s_norm3(support_memory))
        return query_tokens, support_memory


class LinearBidirectionalMatcher(nn.Module):
    """BrainMATCH Stage 2: Deformation-guided tokenization and bidirectional support-query matcher.

    Operates on a 32x32x32 volumetric grid (32,768 tokens) using a 2,048-entry learnable label
    embedding table, learnable + whole-brain bounding-box positional encoding, and three
    bidirectional kernelized linear transformer layers (6.41M active parameters).
    Outputs the 192-channel support-conditioned evidence volume E_match in R^{192x32x32x32}.
    """

    def __init__(self, model_cfg: dict[str, Any] | None = None) -> None:
        super().__init__()
        cfg = dict(model_cfg or {})
        self.feature_channels = int(cfg.get("feature_channels", 192))
        self.match_dim = int(cfg.get("match_dim", 192))
        self.value_dim = int(cfg.get("value_dim", 48))
        self.num_heads = int(cfg.get("num_heads", 8))
        self.num_layers = int(cfg.get("num_layers", 3))
        self.two_way_scale = float(cfg.get("two_way_scale", 0.10))
        self.max_mask_labels = int(cfg.get("max_mask_labels", 2048))
        self.coord_embed_scale = float(cfg.get("coord_embed_scale", 1.0))
        dropout = float(cfg.get("dropout", 0.0))

        self.q_proj = nn.Conv3d(self.feature_channels, self.match_dim, kernel_size=1, bias=False)
        self.s_proj = nn.Conv3d(self.feature_channels, self.match_dim, kernel_size=1, bias=False)
        self.s_value_proj = nn.Conv3d(self.feature_channels, self.value_dim, kernel_size=1, bias=False)
        self.s_refined_value_proj = nn.Conv3d(self.match_dim, self.value_dim, kernel_size=1, bias=False)
        nn.init.zeros_(self.s_refined_value_proj.weight)

        self.decoded_proj = nn.Sequential(
            nn.Conv3d(self.match_dim + self.feature_channels, self.value_dim, kernel_size=1, bias=False),
            nn.GroupNorm(groups_for(self.value_dim), self.value_dim),
            nn.GELU(),
            ConvNeXtBlock3D(self.value_dim, expansion=2),
        )
        self.pos_embed = nn.Parameter(torch.randn(1, self.match_dim, 16, 32, 32) * 0.02)
        self.coord_encoder = nn.Sequential(
            nn.Conv3d(3, self.match_dim, kernel_size=1),
            nn.GELU(),
            nn.Conv3d(self.match_dim, self.match_dim, kernel_size=1),
        )
        self.mask_embedding = nn.Embedding(self.max_mask_labels, self.match_dim)
        self.mask_smooth = nn.Sequential(
            nn.Conv3d(self.match_dim, self.match_dim, kernel_size=3, padding=1, groups=self.match_dim, bias=False),
            nn.GroupNorm(groups_for(self.match_dim), self.match_dim),
            nn.GELU(),
            nn.Conv3d(self.match_dim, self.match_dim, kernel_size=1),
        )
        self.layers = nn.ModuleList(
            [
                BidirectionalLinearTransformerLayer(
                    self.match_dim,
                    num_heads=self.num_heads,
                    mlp_ratio=2.0,
                    dropout=dropout,
                    two_way_scale=self.two_way_scale,
                )
                for _ in range(self.num_layers)
            ]
        )

    def _positional_encoding(
        self,
        size: tuple[int, int, int],
        coord: torch.Tensor | None,
        *,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        if tuple(self.pos_embed.shape[-3:]) == tuple(size):
            learned = self.pos_embed.to(device=device, dtype=dtype)
        else:
            learned = F.interpolate(self.pos_embed, size=size, mode="trilinear", align_corners=False).to(
                device=device,
                dtype=dtype,
            )
        if coord is None:
            return learned
        if tuple(coord.shape[-3:]) != tuple(size):
            coord = F.interpolate(coord.float(), size=size, mode="trilinear", align_corners=False)
        return learned + self.coord_encoder(coord.to(device=device, dtype=dtype)) * self.coord_embed_scale

    def _embed_labels(self, labels: torch.Tensor, size: tuple[int, int, int], dtype: torch.dtype) -> torch.Tensor:
        labels = resize_label(labels, size).clamp(min=0, max=self.mask_embedding.num_embeddings - 1).long()
        embedded = self.mask_embedding(labels).permute(0, 4, 1, 2, 3).to(dtype=dtype)
        return self.mask_smooth(embedded)

    def forward(
        self,
        query_feature: torch.Tensor,
        warped_support_feature: torch.Tensor,
        warped_support_label: torch.Tensor,
        *,
        query_coord: torch.Tensor | None = None,
        support_coord: torch.Tensor | None = None,
    ) -> MatcherOutput:
        if query_feature.shape[-3:] != warped_support_feature.shape[-3:]:
            raise ValueError("query_feature and warped_support_feature must share the same 3D grid shape.")
        batch, _, depth, height, width = query_feature.shape
        size = (depth, height, width)

        q_pos = self._positional_encoding(size, query_coord, device=query_feature.device, dtype=query_feature.dtype)
        s_pos = self._positional_encoding(
            size,
            query_coord if support_coord is None else support_coord,
            device=query_feature.device,
            dtype=query_feature.dtype,
        )

        q_tokens = (self.q_proj(query_feature) + q_pos).flatten(2).transpose(1, 2)
        s_memory = (
            self.s_proj(warped_support_feature)
            + self._embed_labels(warped_support_label, size, query_feature.dtype)
            + s_pos
        ).flatten(2).transpose(1, 2)

        for layer in self.layers:
            q_tokens, s_memory = layer(q_tokens, s_memory)

        enhanced_query = q_tokens.transpose(1, 2).reshape(batch, self.match_dim, depth, height, width)
        decoded_query = self.decoded_proj(torch.cat([query_feature, enhanced_query], dim=1))
        support_refined = s_memory.transpose(1, 2).reshape(batch, self.match_dim, depth, height, width)
        support_value = self.s_value_proj(warped_support_feature) + self.s_refined_value_proj(support_refined)
        return MatcherOutput(
            enhanced_query_features=enhanced_query,
            decoded_query_feature=decoded_query,
            support_value_feature=support_value,
            warped_label_feature=resize_label(warped_support_label, size),
        )
