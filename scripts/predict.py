#!/usr/bin/env python3
"""Run end-to-end BrainMATCH 3D volumetric brain parcellation for a query T1w MRI volume.

Performs deterministic single-pass sliding-window parcellation (27 overlapping 128^3 windows,
64^3 stride, 3D Hann blending) conditioned on a single annotated reference scan (support),
and exports the predicted parcellation in native NIfTI geometry with original atlas label IDs.

Default arguments run directly on the bundled Schaefer-100 example pair:
  - Support scan: demo_data/schaefer100/data/100307 (T1w + Schaefer-100 parcellation)
  - Query scan:   demo_data/schaefer100/data/101107 (held-out T1w + optional reference GT)
"""

from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from brainmatch.config import load_config, resolve_device, resolve_repo_path
from brainmatch.data import build_atlas_specs_from_config, resolve_volume_path
from brainmatch.inference import load_support_template, parcellate_volume
from brainmatch.model import BrainMATCH


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="BrainMATCH full-volume 3D brain MRI parcellation conditioned on a reference support scan."
    )
    parser.add_argument("--config", default="configs/brainmatch_schaefer100.yaml", help="Path to YAML/JSON config.")
    parser.add_argument("--stage1-checkpoint", default="", help="Optional override for Stage-1 encoder checkpoint.")
    parser.add_argument("--stage2-checkpoint", default="", help="Optional override for Stage-2 matcher checkpoint.")
    parser.add_argument("--stage3-checkpoint", default="", help="Optional override for Stage-3 decoder checkpoint.")
    parser.add_argument("--atlas-key", default="", help="Target atlas key (defaults to the first atlas in config).")
    parser.add_argument("--support-id", default="100307", help="Support subject ID under data.data_dir.")
    parser.add_argument("--query-id", default="101107", help="Query subject ID under data.data_dir.")
    parser.add_argument("--support-image", default="", help="Direct path to support T1w MRI volume (.mgz/.nii.gz).")
    parser.add_argument("--support-label", default="", help="Direct path to support label volume (.nii.gz/.mgz).")
    parser.add_argument("--query-image", default="", help="Direct path to query T1w MRI volume (.mgz/.nii.gz).")
    parser.add_argument("--query-label", default="", help="Optional path to reference query label for Dice evaluation.")
    parser.add_argument("--skip-gt-eval", action="store_true", help="Skip Dice evaluation even if a query label exists.")
    parser.add_argument("--output-dir", default="outputs/demo_schaefer100", help="Directory for predicted NIfTI and JSON.")
    parser.add_argument("--device", default="cuda", help="Compute device (e.g., cuda, cuda:0, cpu).")
    parser.add_argument("--no-amp", action="store_true", help="Disable CUDA automatic mixed precision.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    device = resolve_device(args.device)

    ckpt_cfg = config.get("checkpoints", {})
    model_cfg = config.get("model", {})
    data_cfg = config.get("data", {})
    infer_cfg = config.get("inference", {})

    stage1_ckpt = args.stage1_checkpoint or ckpt_cfg["stage1"]
    stage2_ckpt = args.stage2_checkpoint or ckpt_cfg["stage2"]
    stage3_ckpt = args.stage3_checkpoint or ckpt_cfg["stage3"]

    atlas_specs = build_atlas_specs_from_config(config)
    if args.atlas_key:
        matched = [spec for spec in atlas_specs if spec.key == args.atlas_key]
        if not matched:
            raise KeyError(f"Unknown --atlas-key={args.atlas_key!r}; available={[s.key for s in atlas_specs]}")
        atlas_spec = matched[0]
    else:
        atlas_spec = atlas_specs[0]

    data_root = resolve_repo_path(data_cfg["data_dir"])
    image_name = str(data_cfg.get("image_name", "brain.mgz"))
    img_size = int(data_cfg.get("img_size", 256))

    support_image_path = (
        resolve_repo_path(args.support_image)
        if args.support_image
        else resolve_volume_path(data_root / args.support_id / "T1w", image_name)
    )
    support_label_path = (
        resolve_repo_path(args.support_label)
        if args.support_label
        else resolve_volume_path(data_root / args.support_id / "T1w", atlas_spec.name)
    )
    query_image_path = (
        resolve_repo_path(args.query_image)
        if args.query_image
        else resolve_volume_path(data_root / args.query_id / "T1w", image_name)
    )

    query_label_path: Path | None = None
    if not args.skip_gt_eval:
        if args.query_label:
            query_label_path = resolve_repo_path(args.query_label)
        else:
            try:
                query_label_path = resolve_volume_path(data_root / args.query_id / "T1w", atlas_spec.name)
            except FileNotFoundError:
                query_label_path = None

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    query_tag = args.query_id if not args.query_image else Path(args.query_image).name.split(".")[0]
    pred_out = output_dir / f"{query_tag}_{atlas_spec.key}_pred.nii.gz"
    metrics_out = output_dir / f"{query_tag}_{atlas_spec.key}_metrics.json"

    print(f"[BrainMATCH] Device:        {device}", flush=True)
    print(f"[BrainMATCH] Atlas:         {atlas_spec.key} ({atlas_spec.num_foreground} foreground regions)", flush=True)
    print(f"[BrainMATCH] Support image: {support_image_path}", flush=True)
    print(f"[BrainMATCH] Support label: {support_label_path}", flush=True)
    print(f"[BrainMATCH] Query image:   {query_image_path}", flush=True)
    if query_label_path is not None:
        print(f"[BrainMATCH] Query GT:      {query_label_path}", flush=True)

    model, _ = BrainMATCH.from_checkpoints(
        stage1_checkpoint=stage1_ckpt,
        stage2_checkpoint=stage2_ckpt,
        stage3_checkpoint=stage3_ckpt,
        stage1_config=model_cfg.get("stage1_config"),
        stage2_config=model_cfg.get("stage2_config"),
        stage3_config=model_cfg,
        atlas_specs=atlas_specs,
        device=device,
    )

    support_template = load_support_template(
        support_image_path,
        support_label_path,
        atlas_spec,
        img_size=img_size,
    )

    patch_size = tuple(int(v) for v in infer_cfg.get("patch_size", [128, 128, 128]))
    stride = tuple(int(v) for v in infer_cfg.get("stride", [64, 64, 64]))
    blend = str(infer_cfg.get("blend", "hann"))
    cpu_half = bool(infer_cfg.get("cpu_half", True))
    use_amp = bool(infer_cfg.get("amp", True)) and not args.no_amp

    pred_native, metrics = parcellate_volume(
        model=model,
        atlas_spec=atlas_spec,
        query_image_path=query_image_path,
        support_template=support_template,
        device=device,
        img_size=img_size,
        patch_size=patch_size,
        stride=stride,
        blend=blend,
        amp=use_amp,
        cpu_half=cpu_half,
        query_label_path=query_label_path,
        output_nifti_path=pred_out,
        show_progress=True,
    )

    summary = {
        "framework": "BrainMATCH",
        "atlas_key": atlas_spec.key,
        "atlas_name": atlas_spec.name,
        "num_foreground_regions": atlas_spec.num_foreground,
        "num_classes": atlas_spec.num_classes,
        "support_id": args.support_id,
        "query_id": query_tag,
        "prediction_nifti": str(pred_out),
        "prediction_shape": [int(v) for v in pred_native.shape],
        "metrics": metrics,
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
    }
    metrics_out.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    print("\n=== BrainMATCH Parcellation Summary ===", flush=True)
    print(f"Saved prediction: {pred_out} (shape={pred_native.shape})", flush=True)
    print(f"Saved metrics:    {metrics_out}", flush=True)
    print(f"Runtime:          {metrics['elapsed_seconds']}s ({metrics['windows']} windows)", flush=True)
    if "macro_dice" in metrics:
        print(f"Macro Dice ({atlas_spec.num_foreground} regions): {metrics['macro_dice']:.4f}", flush=True)
        print(f"Foreground Union Dice:     {metrics['foreground_dice']:.4f}", flush=True)


if __name__ == "__main__":
    main()
