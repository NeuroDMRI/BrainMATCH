"""Stage 1: 3D Swin-FPN anatomical encoder and feature-space registration head."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from brainmatch.blocks import FPNResidualBlock3D, IdentityExpand3D, groups_for
from brainmatch.ops import warp_image


def _as_3tuple(value: int | list[int] | tuple[int, int, int]) -> tuple[int, int, int]:
    if isinstance(value, int):
        return (value, value, value)
    return tuple(int(v) for v in value)


class FPNNeck3D(nn.Module):
    """Multiscale 3D Feature Pyramid Network with top-down, bottom-up, and residual aggregation."""

    def __init__(
        self,
        input_channels: list[int],
        out_channels: int,
        *,
        num_blocks: int = 3,
        expansion: int = 2,
        output_level: int = 0,
        init_scale: float = 1.0,
    ) -> None:
        super().__init__()
        self.output_level = int(output_level)
        self.lateral_convs = nn.ModuleList([nn.Conv3d(in_ch, out_channels, kernel_size=1) for in_ch in input_channels])
        groups = groups_for(int(out_channels))
        self.output_convs = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv3d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
                    nn.GroupNorm(groups, out_channels),
                    nn.GELU(),
                )
                for _ in input_channels
            ]
        )
        self.refine_blocks = nn.ModuleList(
            [
                nn.Sequential(
                    *[
                        FPNResidualBlock3D(out_channels, expansion=expansion, layer_scale=1e-3)
                        for _ in range(int(num_blocks))
                    ]
                )
                for _ in input_channels
            ]
        )
        self.bottom_up_blocks = nn.ModuleList(
            [
                nn.Sequential(
                    *[
                        FPNResidualBlock3D(out_channels, expansion=expansion, layer_scale=1e-3)
                        for _ in range(max(1, int(num_blocks) // 2))
                    ]
                )
                for _ in input_channels[1:]
            ]
        )
        self.fusion = nn.Sequential(
            nn.Conv3d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(groups, out_channels),
            nn.GELU(),
            FPNResidualBlock3D(out_channels, expansion=expansion, layer_scale=1e-3),
        )
        self.strong_scale = nn.Parameter(torch.tensor(float(init_scale)))

    def forward(self, features: list[torch.Tensor]) -> torch.Tensor:
        laterals = [conv(feat) for feat, conv in zip(features, self.lateral_convs)]
        top_down = self.output_convs[-1](laterals[-1])
        pyramid = [top_down]
        for idx in range(len(laterals) - 2, -1, -1):
            top_down = F.interpolate(top_down, size=laterals[idx].shape[-3:], mode="trilinear", align_corners=False)
            top_down = self.output_convs[idx](laterals[idx] + top_down)
            pyramid.append(top_down)
        pyramid = list(reversed(pyramid))
        base_output = pyramid[self.output_level]

        refined = [block(feat) for feat, block in zip(pyramid, self.refine_blocks)]
        for idx in range(1, len(refined)):
            down = F.interpolate(refined[idx - 1], size=refined[idx].shape[-3:], mode="trilinear", align_corners=False)
            refined[idx] = self.bottom_up_blocks[idx - 1](refined[idx] + down)

        target_shape = refined[self.output_level].shape[-3:]
        fused = torch.zeros_like(refined[self.output_level])
        for feat in refined:
            if tuple(feat.shape[-3:]) != tuple(target_shape):
                feat = F.interpolate(feat, size=target_shape, mode="trilinear", align_corners=False)
            fused.add_(feat)
        fused = self.fusion(fused / float(len(refined)))
        return base_output + self.strong_scale * fused


class FeatureRegBlock3D(nn.Module):
    """Two-convolution 3D U-Net block used in the Stage-1 feature-space registration head."""

    def __init__(self, in_channels: int, out_channels: int, *, stride: int = 1) -> None:
        super().__init__()
        groups = groups_for(int(out_channels))
        self.block = nn.Sequential(
            nn.Conv3d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False),
            nn.GroupNorm(groups, out_channels),
            nn.GELU(),
            nn.Conv3d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(groups, out_channels),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class FeatureRegistrationHead3D(nn.Module):
    """3-level 3D U-Net predicting a bounded support-to-query displacement field on the 64^3 FPN grid.

    Takes the four-way feature concatenation [F_q, F_s, |F_q - F_s|, F_q * F_s] and outputs
    phi = max_flow * tanh(.) with max_flow = 6.0 feature voxels (approx. +/- 12 mm).
    """

    def __init__(
        self,
        in_channels: int = 192,
        *,
        embed_channels: int = 48,
        base_channels: int = 48,
        max_flow: float = 6.0,
    ) -> None:
        super().__init__()
        embed_channels = int(embed_channels)
        base_channels = int(base_channels)
        self.max_flow = float(max_flow)
        self.feature_proj = nn.Sequential(
            nn.Conv3d(in_channels, embed_channels, kernel_size=1, bias=False),
            nn.GroupNorm(groups_for(embed_channels), embed_channels),
            nn.GELU(),
        )
        pair_channels = embed_channels * 4
        self.enc1 = FeatureRegBlock3D(pair_channels, base_channels)
        self.enc2 = FeatureRegBlock3D(base_channels, base_channels * 2, stride=2)
        self.enc3 = FeatureRegBlock3D(base_channels * 2, base_channels * 4, stride=2)
        self.dec2 = FeatureRegBlock3D(base_channels * 6, base_channels * 2)
        self.dec1 = FeatureRegBlock3D(base_channels * 3, base_channels)
        self.flow_head = nn.Conv3d(base_channels, 3, kernel_size=3, padding=1)
        nn.init.zeros_(self.flow_head.weight)
        nn.init.zeros_(self.flow_head.bias)

    def forward(self, query_features: torch.Tensor, support_features: torch.Tensor) -> torch.Tensor:
        fixed = self.feature_proj(query_features)
        moving = self.feature_proj(support_features)
        pair = torch.cat([fixed, moving, (fixed - moving).abs(), fixed * moving], dim=1)
        e1 = self.enc1(pair)
        e2 = self.enc2(e1)
        e3 = self.enc3(e2)
        d2 = F.interpolate(e3, size=e2.shape[-3:], mode="trilinear", align_corners=False)
        d2 = self.dec2(torch.cat([d2, e2], dim=1))
        d1 = F.interpolate(d2, size=e1.shape[-3:], mode="trilinear", align_corners=False)
        d1 = self.dec1(torch.cat([d1, e1], dim=1))
        return torch.tanh(self.flow_head(d1)) * self.max_flow


class Stage1AnatomicalEncoder(nn.Module):
    """BrainMATCH Stage 1: 3D Swin Transformer + FPN Neck + 3D Feature-Space Registration Head.

    Active parameter breakdown (default paper configuration):
      - 3D Swin Transformer backbone: 11.36M
      - 3D FPN neck & residual projection: 9.34M
      - 3D feature-space registration head: 3.44M
      - Total Stage-1 active parameters: 24.14M
    """

    def __init__(self, model_cfg: dict[str, Any] | None = None) -> None:
        super().__init__()
        try:
            from monai.networks.nets.swin_unetr import SwinTransformer
        except ModuleNotFoundError as exc:
            raise ModuleNotFoundError("MONAI is required for BrainMATCH Stage 1 (3D Swin Transformer).") from exc

        cfg = dict(model_cfg or {})
        feature_size = int(cfg.get("feature_size", 48))
        self.normalize = bool(cfg.get("normalize", True))
        self.fpn_levels = [int(v) for v in cfg.get("fpn_levels", [0, 1, 2, 3, 4])]
        self.fpn_residual_level = int(cfg.get("fpn_residual_level", 0))
        self.fpn_out_channels = int(cfg.get("fpn_out_channels", 192))

        self.backbone = SwinTransformer(
            in_chans=int(cfg.get("in_channels", 1)),
            embed_dim=feature_size,
            window_size=_as_3tuple(cfg.get("window_size", 7)),
            patch_size=_as_3tuple(cfg.get("patch_size", 2)),
            depths=tuple(int(v) for v in cfg.get("depths", [2, 2, 6, 2])),
            num_heads=tuple(int(v) for v in cfg.get("num_heads", [3, 6, 12, 24])),
            mlp_ratio=float(cfg.get("mlp_ratio", 4.0)),
            qkv_bias=bool(cfg.get("qkv_bias", True)),
            drop_rate=float(cfg.get("drop_rate", 0.0)),
            attn_drop_rate=float(cfg.get("attn_drop_rate", 0.0)),
            drop_path_rate=float(cfg.get("dropout_path_rate", 0.0)),
            patch_norm=bool(cfg.get("patch_norm", False)),
            use_checkpoint=bool(cfg.get("use_checkpoint", False)),
            spatial_dims=3,
            use_v2=bool(cfg.get("use_v2", False)),
        )

        fpn_input_channels = [feature_size * (2**level) for level in self.fpn_levels]
        self.fpn = FPNNeck3D(
            fpn_input_channels,
            self.fpn_out_channels,
            num_blocks=int(cfg.get("fpn_blocks", 3)),
            expansion=int(cfg.get("fpn_expansion", 2)),
            output_level=int(cfg.get("fpn_output_level", 0)),
            init_scale=float(cfg.get("fpn_plus_init_scale", 1.0)),
        )
        residual_channels = feature_size * (2**self.fpn_residual_level)
        if residual_channels != self.fpn_out_channels:
            self.fpn_residual_proj: nn.Module = IdentityExpand3D(residual_channels, self.fpn_out_channels)
        else:
            self.fpn_residual_proj = nn.Identity()
        self.fpn_residual_scale = nn.Parameter(torch.tensor(float(cfg.get("fpn_init_scale", 0.5))))

        self.registration_head = FeatureRegistrationHead3D(
            self.fpn_out_channels,
            embed_channels=int(cfg.get("registration_embed_channels", 48)),
            base_channels=int(cfg.get("registration_base_channels", 48)),
            max_flow=float(cfg.get("registration_max_flow", 6.0)),
        )

    def encode_backbone(self, image: torch.Tensor) -> list[torch.Tensor]:
        """Extract five hierarchical Swin feature maps H_0..H_4 ({48, 96, 192, 384, 768})."""
        return self.backbone(image, self.normalize)

    def fpn_features(self, hidden_states: list[torch.Tensor]) -> torch.Tensor:
        """Aggregate multiscale Swin hidden states into 192-channel 64^3 FPN features."""
        pyramid_feat = self.fpn([hidden_states[level] for level in self.fpn_levels])
        residual = self.fpn_residual_proj(hidden_states[self.fpn_residual_level])
        if tuple(residual.shape[-3:]) != tuple(pyramid_feat.shape[-3:]):
            residual = F.interpolate(residual, size=pyramid_feat.shape[-3:], mode="trilinear", align_corners=False)
        return residual + self.fpn_residual_scale * pyramid_feat

    def predict_flow(self, query_features: torch.Tensor, support_features: torch.Tensor) -> torch.Tensor:
        """Predict bounded 3D support-to-query displacement field phi on the 64^3 FPN grid."""
        return self.registration_head(query_features, support_features)

    def forward(self, query_image: torch.Tensor, support_image: torch.Tensor) -> dict[str, Any]:
        """Encode query and support crops, estimate local flow phi, and warp support features."""
        query_states = self.encode_backbone(query_image)
        support_states = self.encode_backbone(support_image)
        query_features = self.fpn_features(query_states)
        support_features = self.fpn_features(support_states)
        flow = self.predict_flow(query_features, support_features)
        warped_support_features = warp_image(support_features, flow, mode="bilinear")
        return {
            "query_states": query_states,
            "query_features": query_features,
            "support_features": support_features,
            "warped_support_features": warped_support_features,
            "flow": flow,
        }
