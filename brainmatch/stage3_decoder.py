"""Stage 3: Matcher-guided feature injection, SwinUNETR U-Net decoder, and atlas-specific head."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from brainmatch.blocks import ConvNeXtBlock3D, groups_for
from brainmatch.data import AtlasSpec


def make_fusion_adapter(
    feature_channels: int = 48,
    matcher_channels: int = 192,
    hidden_channels: int = 192,
) -> nn.Sequential:
    """Lightweight 3D fusion adapter injecting E_match (192ch) into Swin H_0 (48ch) at 64^3 (0.21M)."""
    return nn.Sequential(
        nn.Conv3d(int(feature_channels) + int(matcher_channels), int(hidden_channels), kernel_size=1, bias=False),
        nn.GroupNorm(groups_for(int(hidden_channels)), int(hidden_channels)),
        nn.GELU(),
        ConvNeXtBlock3D(int(hidden_channels), expansion=2),
        nn.Conv3d(int(hidden_channels), int(feature_channels), kernel_size=1, bias=False),
        nn.GroupNorm(groups_for(int(feature_channels)), int(feature_channels)),
        nn.GELU(),
    )


class AtlasPredictionHead3D(nn.Module):
    """Atlas-specific 3D prediction head (0.08M parameters for 100-class Schaefer)."""

    def __init__(self, channels: int, num_classes: int, *, blocks: int = 1) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        for _ in range(max(0, int(blocks))):
            layers.extend(
                [
                    nn.Conv3d(int(channels), int(channels), kernel_size=3, padding=1, bias=False),
                    nn.GroupNorm(groups_for(int(channels)), int(channels)),
                    nn.GELU(),
                    ConvNeXtBlock3D(int(channels), expansion=2),
                ]
            )
        self.adapter: nn.Module = nn.Sequential(*layers) if layers else nn.Identity()
        self.adapter_scale = nn.Parameter(torch.zeros((), dtype=torch.float32)) if layers else None
        self.out = nn.Conv3d(int(channels), int(num_classes), kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.adapter_scale is not None:
            x = x + self.adapter_scale.to(dtype=x.dtype) * self.adapter(x)
        return self.out(x)


class SwinUNETRDecoder3D(nn.Module):
    """Shared multiscale 3D SwinUNETR U-Net decoder operating on Swin hidden states H_0..H_4 (54.12M)."""

    def __init__(self, in_channels: int = 1, feature_size: int = 48, norm_name: str = "instance") -> None:
        super().__init__()
        try:
            from monai.networks.blocks import UnetrBasicBlock, UnetrUpBlock
        except ModuleNotFoundError as exc:
            raise ModuleNotFoundError("MONAI is required for BrainMATCH Stage 3 (SwinUNETR U-Net decoder).") from exc

        fs = int(feature_size)
        self.encoder1 = UnetrBasicBlock(3, int(in_channels), fs, kernel_size=3, stride=1, norm_name=norm_name, res_block=True)
        self.encoder2 = UnetrBasicBlock(3, fs, fs, kernel_size=3, stride=1, norm_name=norm_name, res_block=True)
        self.encoder3 = UnetrBasicBlock(3, 2 * fs, 2 * fs, kernel_size=3, stride=1, norm_name=norm_name, res_block=True)
        self.encoder4 = UnetrBasicBlock(3, 4 * fs, 4 * fs, kernel_size=3, stride=1, norm_name=norm_name, res_block=True)
        self.encoder10 = UnetrBasicBlock(3, 16 * fs, 16 * fs, kernel_size=3, stride=1, norm_name=norm_name, res_block=True)
        self.decoder5 = UnetrUpBlock(3, 16 * fs, 8 * fs, kernel_size=3, upsample_kernel_size=2, norm_name=norm_name, res_block=True)
        self.decoder4 = UnetrUpBlock(3, 8 * fs, 4 * fs, kernel_size=3, upsample_kernel_size=2, norm_name=norm_name, res_block=True)
        self.decoder3 = UnetrUpBlock(3, 4 * fs, 2 * fs, kernel_size=3, upsample_kernel_size=2, norm_name=norm_name, res_block=True)
        self.decoder2 = UnetrUpBlock(3, 2 * fs, fs, kernel_size=3, upsample_kernel_size=2, norm_name=norm_name, res_block=True)
        self.decoder1 = UnetrUpBlock(3, fs, fs, kernel_size=3, upsample_kernel_size=2, norm_name=norm_name, res_block=True)

    def forward(self, image: torch.Tensor, hidden_states: list[torch.Tensor]) -> torch.Tensor:
        enc0 = self.encoder1(image)
        enc1 = self.encoder2(hidden_states[0])
        enc2 = self.encoder3(hidden_states[1])
        enc3 = self.encoder4(hidden_states[2])
        dec4 = self.encoder10(hidden_states[4])
        dec3 = self.decoder5(dec4, hidden_states[3])
        dec2 = self.decoder4(dec3, enc3)
        dec1 = self.decoder3(dec2, enc2)
        dec0 = self.decoder2(dec1, enc1)
        return self.decoder1(dec0, enc0)


class Stage3TargetAtlasDecoder(nn.Module):
    """BrainMATCH Stage 3: Matcher feature injection + SwinUNETR U-Net decoder + atlas heads.

    Active parameter breakdown for a 100-class cortical protocol (Schaefer-100):
      - Lightweight fusion adapter: 0.21M
      - Shared SwinUNETR U-Net decoder: 54.12M
      - Atlas-specific prediction head: 0.08M
      - Total Stage-3 active parameters: 54.41M
    """

    def __init__(self, model_cfg: dict[str, Any], atlas_specs: list[AtlasSpec]) -> None:
        super().__init__()
        cfg = dict(model_cfg or {})
        feature_size = int(cfg.get("feature_size", 48))
        matcher_channels = int(cfg.get("matcher_channels", 192))
        fusion_hidden = int(cfg.get("fusion_hidden_channels", max(feature_size, matcher_channels)))
        self.fusion_levels = tuple(sorted({int(v) for v in cfg.get("fusion_levels", [0])}))
        if any(level < 0 or level > 4 for level in self.fusion_levels):
            raise ValueError("fusion_levels entries must lie in [0, 4].")

        hidden_channels_by_level = [feature_size * (2**idx) for idx in range(5)]
        self.fusion_adapters = nn.ModuleDict(
            {
                str(level): make_fusion_adapter(
                    hidden_channels_by_level[level],
                    matcher_channels,
                    max(fusion_hidden, hidden_channels_by_level[level]),
                )
                for level in self.fusion_levels
            }
        )
        self.decoder = SwinUNETRDecoder3D(
            in_channels=int(cfg.get("in_channels", 1)),
            feature_size=feature_size,
            norm_name=str(cfg.get("norm_name", "instance")),
        )
        private_blocks = int(cfg.get("atlas_private_blocks", 1))
        self.atlas_heads = nn.ModuleDict(
            {
                spec.key: AtlasPredictionHead3D(feature_size, spec.num_classes, blocks=private_blocks)
                for spec in atlas_specs
            }
        )

    def _inject_matcher_feature(
        self,
        hidden_state: torch.Tensor,
        matcher_feature: torch.Tensor,
        level: int,
    ) -> torch.Tensor:
        if tuple(matcher_feature.shape[-3:]) != tuple(hidden_state.shape[-3:]):
            matcher_feature = F.interpolate(
                matcher_feature,
                size=tuple(int(v) for v in hidden_state.shape[-3:]),
                mode="trilinear",
                align_corners=False,
            )
        fused_input = torch.cat([hidden_state, matcher_feature.to(dtype=hidden_state.dtype)], dim=1)
        return self.fusion_adapters[str(int(level))](fused_input)

    def decode_features(
        self,
        query_image: torch.Tensor,
        query_hidden_states: list[torch.Tensor],
        matcher_feature: torch.Tensor,
    ) -> torch.Tensor:
        states = list(query_hidden_states)
        for level in self.fusion_levels:
            states[level] = self._inject_matcher_feature(states[level], matcher_feature, level)
        return self.decoder(query_image, states)

    def forward(
        self,
        query_image: torch.Tensor,
        query_hidden_states: list[torch.Tensor],
        matcher_feature: torch.Tensor,
        atlas_key: str,
    ) -> torch.Tensor:
        features = self.decode_features(query_image, query_hidden_states, matcher_feature)
        if atlas_key not in self.atlas_heads:
            raise KeyError(f"Unknown atlas_key={atlas_key!r}; available={sorted(self.atlas_heads.keys())}")
        return self.atlas_heads[str(atlas_key)](features)
