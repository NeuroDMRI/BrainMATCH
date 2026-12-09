"""Shared 3D neural network building blocks for BrainMATCH."""

from __future__ import annotations

import torch
import torch.nn as nn


def groups_for(channels: int, max_groups: int = 8) -> int:
    """Select the largest GroupNorm group count <= max_groups dividing channels."""
    groups = min(int(max_groups), int(channels))
    while groups > 1 and int(channels) % groups != 0:
        groups -= 1
    return groups


class IdentityExpand3D(nn.Conv3d):
    """Pointwise 3D channel expansion initialized as an identity projection."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__(in_channels, out_channels, kernel_size=1)
        nn.init.zeros_(self.weight)
        nn.init.zeros_(self.bias)
        for idx in range(min(int(in_channels), int(out_channels))):
            self.weight.data[idx, idx, 0, 0, 0] = 1.0


class FPNResidualBlock3D(nn.Module):
    """Depthwise-separable 3D residual block with learnable scalar layer scaling."""

    def __init__(self, channels: int, *, expansion: int = 2, layer_scale: float = 1e-3) -> None:
        super().__init__()
        hidden_channels = int(channels) * int(expansion)
        groups = groups_for(int(channels))
        self.net = nn.Sequential(
            nn.Conv3d(channels, channels, kernel_size=3, padding=1, groups=channels, bias=False),
            nn.GroupNorm(groups, channels),
            nn.Conv3d(channels, hidden_channels, kernel_size=1),
            nn.GELU(),
            nn.Conv3d(hidden_channels, channels, kernel_size=1),
        )
        self.scale = nn.Parameter(torch.full((1,), float(layer_scale)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.scale * self.net(x)


class ConvNeXtBlock3D(nn.Module):
    """3D ConvNeXt block with GroupNorm, 1x1x1 inverted bottleneck MLP, and channel layer scale."""

    def __init__(self, channels: int, *, expansion: int = 2, layer_scale: float = 1e-3) -> None:
        super().__init__()
        hidden = int(channels) * int(expansion)
        self.depthwise = nn.Conv3d(channels, channels, kernel_size=3, padding=1, groups=channels, bias=False)
        self.norm = nn.GroupNorm(groups_for(channels), channels)
        self.mlp = nn.Sequential(
            nn.Conv3d(channels, hidden, kernel_size=1),
            nn.GELU(),
            nn.Conv3d(hidden, channels, kernel_size=1),
        )
        self.gamma = nn.Parameter(torch.full((channels,), float(layer_scale)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.depthwise(x)
        x = self.norm(x)
        x = self.mlp(x)
        return residual + self.gamma.view(1, -1, 1, 1, 1) * x
