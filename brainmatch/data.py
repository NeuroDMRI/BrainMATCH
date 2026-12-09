"""Volumetric MRI I/O, standardized preprocessing, and atlas label mapping utilities."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import re
from typing import Any

import nibabel as nib
import numpy as np

from brainmatch.config import resolve_repo_path


@dataclass(frozen=True)
class AtlasSpec:
    """Specification of a volumetric brain parcellation protocol and its contiguous label map."""

    name: str
    key: str
    mapping: dict[int, int]

    @property
    def num_classes(self) -> int:
        return max(self.mapping.values()) + 1

    @property
    def num_foreground(self) -> int:
        return self.num_classes - 1


def safe_atlas_key(name: str) -> str:
    key = re.sub(r"[^A-Za-z0-9_]+", "_", name).strip("_").lower()
    return key or "atlas"


def read_subject_list(path: str | Path) -> list[str]:
    """Read a plain-text subject list with one subject ID per line."""
    return [line.strip() for line in resolve_repo_path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def resolve_volume_path(root: Path, name: str) -> Path:
    """Resolve a 3D neuroimaging volume under root, trying .nii.gz and .mgz extensions."""
    candidates = [root / name]
    if not name.endswith(".nii.gz"):
        candidates.append(root / f"{name}.nii.gz")
    if not name.endswith(".mgz"):
        candidates.append(root / f"{name}.mgz")
    for candidate in candidates:
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"Missing volume {name!r} under {root}; tried: {[str(c) for c in candidates]}")


def load_volume(path: str | Path, dtype: Any = np.float32) -> np.ndarray:
    """Load a 3D NIfTI (.nii/.nii.gz) or FreeSurfer (.mgz) volume into a numpy array."""
    volume_path = resolve_repo_path(path)
    if not volume_path.exists():
        raise FileNotFoundError(f"Missing neuroimaging volume: {volume_path}")
    img = nib.load(str(volume_path))
    return np.asanyarray(img.dataobj).astype(dtype)


def standardize_geometry(arr: np.ndarray, target_hw: tuple[int, int] = (256, 256), *, is_mask: bool = False) -> np.ndarray:
    """Center-crop or zero-pad in-plane dimensions to target_hw and transpose (H, W, D) -> (D, H, W).

    For conformed FreeSurfer 256x256x256 (1.0 mm^3, LIA) volumes, the in-plane resize is an identity map.
    """
    if arr.ndim != 3:
        raise ValueError(f"Expected a 3D volume, got shape {arr.shape}.")
    target_h, target_w = int(target_hw[0]), int(target_hw[1])
    fill = 0 if is_mask else 0.0

    def _center_crop_or_pad(volume: np.ndarray, axis: int, target: int) -> np.ndarray:
        current = int(volume.shape[axis])
        if current > target:
            start = (current - target) // 2
            slices = [slice(None)] * volume.ndim
            slices[axis] = slice(start, start + target)
            volume = volume[tuple(slices)]
            current = target
        if current < target:
            pad_before = (target - current) // 2
            pad_after = target - current - pad_before
            padding = [(0, 0)] * volume.ndim
            padding[axis] = (pad_before, pad_after)
            volume = np.pad(volume, padding, constant_values=fill)
        return volume

    arr = _center_crop_or_pad(arr, 0, target_h)
    arr = _center_crop_or_pad(arr, 1, target_w)
    return np.transpose(arr, (2, 0, 1))


def restore_native_geometry(
    network_zyx: np.ndarray,
    original_shape: tuple[int, int, int],
    target_hw: tuple[int, int] = (256, 256),
) -> np.ndarray:
    """Invert standardize_geometry to map network (D, H, W) predictions back to native (H, W, D) shape."""
    arr_hwd = np.transpose(network_zyx, (1, 2, 0))
    orig_h, orig_w, orig_d = (int(v) for v in original_shape)
    target_h, target_w = int(target_hw[0]), int(target_hw[1])
    if arr_hwd.shape[2] != orig_d:
        raise ValueError(f"Depth mismatch after transpose: pred={arr_hwd.shape}, original={original_shape}.")

    if orig_h > target_h:
        h_start = (orig_h - target_h) // 2
        h_src, h_dst = slice(0, target_h), slice(h_start, h_start + target_h)
    else:
        pad_top = max(0, (target_h - orig_h) // 2)
        h_src, h_dst = slice(pad_top, pad_top + orig_h), slice(0, orig_h)

    if orig_w > target_w:
        w_start = (orig_w - target_w) // 2
        w_src, w_dst = slice(0, target_w), slice(w_start, w_start + target_w)
    else:
        pad_left = max(0, (target_w - orig_w) // 2)
        w_src, w_dst = slice(pad_left, pad_left + orig_w), slice(0, orig_w)

    out = np.zeros((orig_h, orig_w, orig_d), dtype=arr_hwd.dtype)
    out[h_dst, w_dst, :] = arr_hwd[h_src, w_src, :]
    return out


def normalize_brain_intensity(volume: np.ndarray) -> np.ndarray:
    """Z-score normalize intensities exclusively over non-zero brain voxels (v > 0) and clip to [-5, 5]."""
    foreground = volume > 0
    if not foreground.any():
        return np.zeros_like(volume, dtype=np.float32)
    mean = volume[foreground].mean()
    std = volume[foreground].std() + 1e-6
    return np.clip((volume - mean) / std, -5.0, 5.0).astype(np.float32, copy=False)


def load_label_mapping(path: str | Path) -> dict[int, int]:
    """Load a raw-label-to-contiguous-class JSON mapping."""
    payload = json.loads(resolve_repo_path(path).read_text(encoding="utf-8"))
    mapping_payload = payload.get("raw_to_contiguous", payload.get("mapping", payload))
    mapping = {int(raw): int(mapped) for raw, mapped in mapping_payload.items()}
    mapping.setdefault(0, 0)
    return mapping


def apply_label_mapping(mask: np.ndarray, mapping: dict[int, int], *, unknown_to_background: bool = True) -> np.ndarray:
    """Map raw integer atlas labels into contiguous indices 0..C."""
    max_raw = max(label for label in mapping if label >= 0)
    lut = np.full(max_raw + 1, -1, dtype=np.int64)
    for raw, mapped in mapping.items():
        if raw >= 0:
            lut[int(raw)] = int(mapped)
    out = np.full(mask.shape, -1, dtype=np.int64)
    valid = (mask >= 0) & (mask < len(lut))
    out[valid] = lut[mask[valid]]
    unknown = out < 0
    if unknown.any():
        if not unknown_to_background:
            values = np.unique(mask[unknown]).astype(int).tolist()
            raise ValueError(f"Unmapped raw label IDs encountered: {values[:20]}")
        out[unknown] = 0
    return out


def contiguous_to_raw(pred: np.ndarray, mapping: dict[int, int]) -> np.ndarray:
    """Convert contiguous predicted class IDs 0..C back to native atlas label IDs."""
    max_id = int(max(mapping.values()))
    lut = np.zeros(max_id + 1, dtype=np.int32)
    for raw, contiguous in mapping.items():
        if int(contiguous) >= 0:
            lut[int(contiguous)] = int(raw)
    clipped = np.clip(pred.astype(np.int64, copy=False), 0, max_id)
    return lut[clipped].astype(np.int32, copy=False)


def load_preprocessed_t1w(image_path: str | Path, img_size: int = 256) -> tuple[np.ndarray, np.ndarray, tuple[int, int, int]]:
    """Load and standardize a skull-stripped T1-weighted MRI volume."""
    raw = load_volume(image_path, dtype=np.float32)
    orig_shape = tuple(int(v) for v in raw.shape)
    geom = standardize_geometry(raw, (img_size, img_size), is_mask=False)
    brain_mask = (geom > 0).astype(np.uint8)
    image = normalize_brain_intensity(geom)
    return image, brain_mask, orig_shape


def load_preprocessed_label(label_path: str | Path, mapping: dict[int, int], img_size: int = 256) -> np.ndarray:
    """Load, standardize, and remap an integer volumetric parcellation label map."""
    raw = load_volume(label_path, dtype=np.int32)
    geom = standardize_geometry(raw, (img_size, img_size), is_mask=True)
    return apply_label_mapping(geom, mapping, unknown_to_background=True).astype(np.int64, copy=False)


def save_parcellation_nifti(data: np.ndarray, reference_path: str | Path, output_path: str | Path) -> Path:
    """Save an integer 3D parcellation volume preserving reference spatial affine and header."""
    ref = nib.load(str(resolve_repo_path(reference_path)))
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(ref, nib.Nifti1Image):
        header = ref.header.copy()
        header.set_data_dtype(np.int32)
        nii = nib.Nifti1Image(data.astype(np.int32, copy=False), ref.affine, header)
    else:
        nii = nib.Nifti1Image(data.astype(np.int32, copy=False), ref.affine)
    nib.save(nii, str(out_path))
    return out_path


def build_atlas_specs_from_config(config: dict[str, Any]) -> list[AtlasSpec]:
    """Build AtlasSpec objects from configuration atlas definitions."""
    data_cfg = config.get("data", {})
    raw_atlases = data_cfg.get("atlases", [])
    specs: list[AtlasSpec] = []
    for entry in raw_atlases:
        name = str(entry["name"])
        key = str(entry.get("key", safe_atlas_key(name)))
        mapping_file = entry.get("label_mapping_file")
        if not mapping_file:
            raise ValueError(f"Atlas {key!r} requires 'label_mapping_file' in config.")
        mapping = load_label_mapping(mapping_file)
        specs.append(AtlasSpec(name=name, key=key, mapping=mapping))
    if not specs:
        raise ValueError("Configuration 'data.atlases' must specify at least one atlas.")
    return specs
