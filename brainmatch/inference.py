"""Full-volume 3D sliding-window parcellation and volumetric Dice evaluation."""

from __future__ import annotations

import itertools
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch
from tqdm import tqdm

from brainmatch.config import resolve_repo_path
from brainmatch.data import (
    AtlasSpec,
    contiguous_to_raw,
    load_preprocessed_label,
    load_preprocessed_t1w,
    restore_native_geometry,
    save_parcellation_nifti,
)
from brainmatch.model import BrainMATCH
from brainmatch.ops import brain_bbox_from_numpy


def sliding_window_starts(length: int, window: int, stride: int) -> list[int]:
    """Compute 1D sliding-window start indices covering [0, length) with a final aligned window."""
    length = int(length)
    window = int(window)
    stride = max(1, int(stride))
    if length <= window:
        return [0]
    starts = list(range(0, length - window + 1, stride))
    last = length - window
    if starts[-1] != last:
        starts.append(last)
    return starts


def make_hann_window_3d(shape: tuple[int, int, int]) -> torch.Tensor:
    """Construct a separable 3D Hann blending window clamped at 0.05 to avoid zero-weight edges."""
    windows = []
    for size in shape:
        if int(size) <= 1:
            windows.append(torch.ones(int(size), dtype=torch.float16))
        else:
            windows.append(torch.hann_window(int(size), periodic=False).clamp_min(0.05).to(dtype=torch.float16))
    return windows[0][:, None, None] * windows[1][None, :, None] * windows[2][None, None, :]


def macro_foreground_dice(pred: np.ndarray, target: np.ndarray, num_classes: int, *, include_background: bool = False) -> float:
    """Compute macro-averaged foreground Dice similarity coefficient (Paper Eq. 7)."""
    pred_i = pred.astype(np.int64, copy=False)
    target_i = target.astype(np.int64, copy=False)
    valid = (target_i >= 0) & (target_i < int(num_classes)) & (pred_i >= 0) & (pred_i < int(num_classes))
    if not bool(valid.any()):
        return 0.0
    pair = target_i[valid] * int(num_classes) + pred_i[valid]
    confusion = np.bincount(pair.ravel(), minlength=int(num_classes) * int(num_classes)).reshape(
        int(num_classes), int(num_classes)
    )
    tp = np.diag(confusion).astype(np.float64)
    denom = confusion.sum(axis=0).astype(np.float64) + confusion.sum(axis=1).astype(np.float64)
    start = 0 if include_background else 1
    present = denom[start:] > 0
    if not bool(present.any()):
        return 1.0
    dice = (2.0 * tp[start:][present]) / np.maximum(denom[start:][present], 1.0)
    return float(dice.mean())


def foreground_union_dice(pred: np.ndarray, target: np.ndarray) -> float:
    """Compute binary union Dice over all foreground parcels (label > 0)."""
    pred_fg = pred > 0
    target_fg = target > 0
    denom = int(pred_fg.sum() + target_fg.sum())
    if denom == 0:
        return 1.0
    return float((2.0 * int((pred_fg & target_fg).sum())) / max(1, denom))


def per_region_dice_summary(pred: np.ndarray, target: np.ndarray, num_classes: int) -> dict[str, Any]:
    """Compute summary statistics across all present foreground regions."""
    dices: list[float] = []
    for cls in range(1, int(num_classes)):
        p = pred == cls
        t = target == cls
        denom = int(p.sum() + t.sum())
        if denom == 0:
            continue
        dices.append((2.0 * int((p & t).sum())) / denom)
    if not dices:
        return {"present_regions": 0}
    arr = np.asarray(dices, dtype=np.float64)
    return {
        "present_regions": int(len(dices)),
        "mean": float(arr.mean()),
        "median": float(np.median(arr)),
        "std": float(arr.std()),
        "min": float(arr.min()),
        "max": float(arr.max()),
    }


def load_support_template(
    support_image_path: str | Path,
    support_label_path: str | Path,
    atlas_spec: AtlasSpec,
    *,
    img_size: int = 256,
) -> dict[str, Any]:
    """Load and preprocess a reference support MRI volume and its target-atlas label map."""
    image_np, brain_np, orig_shape = load_preprocessed_t1w(support_image_path, img_size=img_size)
    label_np = load_preprocessed_label(support_label_path, atlas_spec.mapping, img_size=img_size)
    return {
        "image": image_np,
        "brain_mask": brain_np,
        "bbox": brain_bbox_from_numpy(brain_np),
        "label": label_np,
        "orig_shape": orig_shape,
    }


@torch.no_grad()
def parcellate_volume(
    *,
    model: BrainMATCH,
    atlas_spec: AtlasSpec,
    query_image_path: str | Path,
    support_template: dict[str, Any],
    device: torch.device,
    img_size: int = 256,
    patch_size: tuple[int, int, int] = (128, 128, 128),
    stride: tuple[int, int, int] = (64, 64, 64),
    blend: str = "hann",
    amp: bool = True,
    cpu_half: bool = True,
    query_label_path: str | Path | None = None,
    output_nifti_path: str | Path | None = None,
    show_progress: bool = True,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Run deterministic single-pass 128^3 sliding-window parcellation on a 256^3 T1w brain volume.

    Uses 27 overlapping 128x128x128 patches (64^3 stride) blended with a 3D Hann window and masks
    non-brain background voxels using the query brain mask.
    """
    model.eval()
    query_img_np, query_brain_np, orig_shape = load_preprocessed_t1w(query_image_path, img_size=img_size)
    depth, height, width = query_img_np.shape
    pd, ph, pw = (int(v) for v in patch_size)
    sd, sh, sw = (int(v) for v in stride)

    starts = list(
        itertools.product(
            sliding_window_starts(depth, pd, sd),
            sliding_window_starts(height, ph, sh),
            sliding_window_starts(width, pw, sw),
        )
    )

    image_t = torch.from_numpy(query_img_np).float().unsqueeze(0).unsqueeze(0).to(device)
    query_bbox = torch.tensor([brain_bbox_from_numpy(query_brain_np)], dtype=torch.long, device=device)
    support_bbox = torch.tensor([support_template["bbox"]], dtype=torch.long, device=device)
    support_img_np = support_template["image"]
    support_lbl_np = support_template["label"]
    s_depth, s_height, s_width = support_img_np.shape

    prob_dtype = torch.float16 if cpu_half else torch.float32
    prob_sum = torch.zeros((atlas_spec.num_classes, depth, height, width), dtype=prob_dtype, device="cpu")
    weight_sum = torch.zeros((1, depth, height, width), dtype=prob_dtype, device="cpu")
    blend_weight = make_hann_window_3d((pd, ph, pw)) if blend.lower() == "hann" else torch.ones((pd, ph, pw), dtype=torch.float16)
    blend_weight = blend_weight.to(dtype=prob_dtype).unsqueeze(0)

    use_amp = bool(amp) and device.type == "cuda"
    t0 = time.perf_counter()
    iterator = tqdm(starts, desc=f"BrainMATCH ({len(starts)} windows)") if show_progress else starts
    for z, y, x in iterator:
        query_patch = image_t[:, :, z : z + pd, y : y + ph, x : x + pw]

        sz = min(max(0, z), max(0, s_depth - pd))
        sy = min(max(0, y), max(0, s_height - ph))
        sx = min(max(0, x), max(0, s_width - pw))
        support_patch = (
            torch.from_numpy(support_img_np[sz : sz + pd, sy : sy + ph, sx : sx + pw].copy())
            .float()
            .unsqueeze(0)
            .unsqueeze(0)
            .to(device)
        )
        support_label_patch = (
            torch.from_numpy(support_lbl_np[sz : sz + pd, sy : sy + ph, sx : sx + pw].copy())
            .long()
            .unsqueeze(0)
            .to(device)
        )
        crop_start = torch.tensor([[z, y, x]], dtype=torch.long, device=device)
        support_crop_start = torch.tensor([[sz, sy, sx]], dtype=torch.long, device=device)

        with torch.amp.autocast("cuda", enabled=use_amp):
            logits = model(
                query_patch,
                support_patch,
                support_label_patch,
                atlas_key=atlas_spec.key,
                crop_start_zyx=crop_start,
                brain_bbox_zyx=query_bbox,
                support_crop_start_zyx=support_crop_start,
                support_brain_bbox_zyx=support_bbox,
            )

        probs = torch.softmax(logits.float(), dim=1).squeeze(0).detach().to(device="cpu", dtype=prob_dtype)
        prob_sum[:, z : z + pd, y : y + ph, x : x + pw].add_(probs * blend_weight)
        weight_sum[:, z : z + pd, y : y + ph, x : x + pw].add_(blend_weight)
        del logits, probs, query_patch, support_patch, support_label_patch

    prob_sum.div_(weight_sum.clamp_min(1e-4))
    pred_contiguous = torch.argmax(prob_sum, dim=0).numpy().astype(np.int32, copy=False)
    pred_contiguous[query_brain_np <= 0] = 0
    elapsed_sec = time.perf_counter() - t0

    pred_raw_zyx = contiguous_to_raw(pred_contiguous, atlas_spec.mapping)
    pred_raw_native = restore_native_geometry(pred_raw_zyx, orig_shape, (img_size, img_size))

    metrics: dict[str, Any] = {
        "windows": len(starts),
        "elapsed_seconds": round(elapsed_sec, 2),
        "pred_foreground_fraction": float((pred_contiguous > 0).mean()),
        "pred_unique_labels": int(len(np.unique(pred_contiguous))),
        "prediction_shape": [int(v) for v in pred_raw_native.shape],
    }

    resolved_query_label = resolve_repo_path(query_label_path) if query_label_path is not None else None
    if resolved_query_label is not None and resolved_query_label.exists():
        target_np = load_preprocessed_label(resolved_query_label, atlas_spec.mapping, img_size=img_size)
        metrics["macro_dice"] = macro_foreground_dice(pred_contiguous, target_np, atlas_spec.num_classes, include_background=False)
        metrics["foreground_dice"] = foreground_union_dice(pred_contiguous, target_np)
        metrics["target_foreground_fraction"] = float((target_np > 0).mean())
        metrics["per_region_summary"] = per_region_dice_summary(pred_contiguous, target_np, atlas_spec.num_classes)

    if output_nifti_path is not None:
        ref_path = resolved_query_label if (resolved_query_label is not None and resolved_query_label.exists()) else query_image_path
        save_parcellation_nifti(pred_raw_native, ref_path, output_nifti_path)

    return pred_raw_native, metrics
