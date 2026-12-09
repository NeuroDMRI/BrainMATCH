"""3D volumetric warping, resampling, and bounding-box coordinate operations."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F


def make_base_grid(
    batch: int,
    depth: int,
    height: int,
    width: int,
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Create a normalized [-1, 1] 3D sampling grid in (x, y, z) coordinate order."""
    z = torch.linspace(-1.0, 1.0, depth, device=device, dtype=dtype)
    y = torch.linspace(-1.0, 1.0, height, device=device, dtype=dtype)
    x = torch.linspace(-1.0, 1.0, width, device=device, dtype=dtype)
    zz, yy, xx = torch.meshgrid(z, y, x, indexing="ij")
    grid = torch.stack([xx, yy, zz], dim=-1)
    return grid.unsqueeze(0).expand(batch, depth, height, width, 3)


def voxel_flow_to_normalized_grid(flow: torch.Tensor) -> torch.Tensor:
    """Convert voxel-space 3D displacement field (dx, dy, dz) to normalized grid_sample coordinates."""
    batch, _, depth, height, width = flow.shape
    base = make_base_grid(batch, depth, height, width, device=flow.device, dtype=flow.dtype)
    scale_x = 2.0 / float(max(1, width - 1))
    scale_y = 2.0 / float(max(1, height - 1))
    scale_z = 2.0 / float(max(1, depth - 1))
    norm_flow = torch.stack(
        [flow[:, 0] * scale_x, flow[:, 1] * scale_y, flow[:, 2] * scale_z],
        dim=-1,
    )
    return base + norm_flow


def resize_flow(flow: torch.Tensor, size: tuple[int, int, int]) -> torch.Tensor:
    """Trilinearly resize a 3D voxel displacement field and rescale displacement magnitudes."""
    old_d, old_h, old_w = flow.shape[-3:]
    new_d, new_h, new_w = (int(v) for v in size)
    out = F.interpolate(flow, size=(new_d, new_h, new_w), mode="trilinear", align_corners=True)
    out[:, 0] *= float(max(1, new_w - 1)) / float(max(1, old_w - 1))
    out[:, 1] *= float(max(1, new_h - 1)) / float(max(1, old_h - 1))
    out[:, 2] *= float(max(1, new_d - 1)) / float(max(1, old_d - 1))
    return out


def warp_image(volume: torch.Tensor, flow: torch.Tensor, *, mode: str = "bilinear") -> torch.Tensor:
    """Warp a 5D tensor [B, C, D, H, W] using a 3D displacement field."""
    if volume.shape[-3:] != flow.shape[-3:]:
        flow = resize_flow(flow, tuple(int(v) for v in volume.shape[-3:]))
    grid = voxel_flow_to_normalized_grid(flow)
    return F.grid_sample(volume, grid, mode=mode, padding_mode="zeros", align_corners=True)


def warp_label(mask: torch.Tensor, flow: torch.Tensor) -> torch.Tensor:
    """Warp a 4D integer label volume [B, D, H, W] via nearest-neighbor sampling."""
    warped = warp_image(mask.unsqueeze(1).float(), flow, mode="nearest")
    return warped.squeeze(1).long()


def resize_label(label: torch.Tensor, size: tuple[int, int, int]) -> torch.Tensor:
    """Nearest-neighbor resize for 4D integer label volumes [B, D, H, W]."""
    if tuple(label.shape[-3:]) == tuple(size):
        return label.long()
    return F.interpolate(label.unsqueeze(1).float(), size=size, mode="nearest").squeeze(1).long()


def brain_bbox_from_numpy(mask: np.ndarray) -> tuple[int, int, int, int, int, int]:
    """Compute tight foreground bounding box (z0, z1, y0, y1, x0, x1) for a 3D brain mask."""
    coords = np.argwhere(mask > 0)
    if coords.size == 0:
        depth, height, width = mask.shape
        return 0, depth, 0, height, 0, width
    z0, y0, x0 = coords.min(axis=0)
    z1, y1, x1 = coords.max(axis=0) + 1
    return int(z0), int(z1), int(y0), int(y1), int(x0), int(x1)


def bbox_coord_from_metadata(
    *,
    crop_start: torch.Tensor,
    brain_bbox: torch.Tensor,
    feature_size: tuple[int, int, int],
    image_size: tuple[int, int, int],
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Compute whole-brain bounding-box-normalized 3D coordinates in [-1, 1], clipped to [-1.5, 1.5]."""
    batch = int(crop_start.shape[0])
    fd, fh, fw = (int(v) for v in feature_size)
    id_, ih, iw = (int(v) for v in image_size)
    z_axis = (torch.arange(fd, device=device, dtype=dtype) + 0.5) * (float(id_) / float(fd)) - 0.5
    y_axis = (torch.arange(fh, device=device, dtype=dtype) + 0.5) * (float(ih) / float(fh)) - 0.5
    x_axis = (torch.arange(fw, device=device, dtype=dtype) + 0.5) * (float(iw) / float(fw)) - 0.5
    zz, yy, xx = torch.meshgrid(z_axis, y_axis, x_axis, indexing="ij")
    local = torch.stack([xx, yy, zz], dim=0).unsqueeze(0).expand(batch, 3, fd, fh, fw)

    start = crop_start.to(device=device, dtype=dtype)
    bbox = brain_bbox.to(device=device, dtype=dtype)
    # Metadata order is (z0, z1, y0, y1, x0, x1); output channels are ordered (x, y, z).
    offset = torch.stack([start[:, 2], start[:, 1], start[:, 0]], dim=1).view(batch, 3, 1, 1, 1)
    lo = torch.stack([bbox[:, 4], bbox[:, 2], bbox[:, 0]], dim=1).view(batch, 3, 1, 1, 1)
    hi = torch.stack([bbox[:, 5] - 1.0, bbox[:, 3] - 1.0, bbox[:, 1] - 1.0], dim=1).view(batch, 3, 1, 1, 1)
    denom = (hi - lo).clamp_min(1.0)
    return (((local + offset - lo) / denom) * 2.0 - 1.0).clamp(-1.5, 1.5)
