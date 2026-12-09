#!/usr/bin/env python3
"""Evaluate BrainMATCH across a cohort of held-out 3D T1w brain MRI scans.

Conditions all query scans on a single fixed reference support scan from the support list
and reports per-subject and cohort-mean macro-averaged foreground Dice (Paper Eq. 7).
"""

from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from brainmatch.config import load_config, resolve_device, resolve_repo_path
from brainmatch.data import build_atlas_specs_from_config, read_subject_list, resolve_volume_path
from brainmatch.inference import load_support_template, parcellate_volume
from brainmatch.model import BrainMATCH


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate BrainMATCH on a cohort of full 3D brain MRI volumes.")
    parser.add_argument("--config", default="configs/brainmatch_schaefer100.yaml", help="Path to YAML/JSON config.")
    parser.add_argument("--stage1-checkpoint", default="", help="Optional override for Stage-1 checkpoint.")
    parser.add_argument("--stage2-checkpoint", default="", help="Optional override for Stage-2 checkpoint.")
    parser.add_argument("--stage3-checkpoint", default="", help="Optional override for Stage-3 checkpoint.")
    parser.add_argument("--atlas-key", default="", help="Target atlas key (defaults to first atlas in config).")
    parser.add_argument("--data-dir", default="", help="Optional override for cohort data directory.")
    parser.add_argument("--support-subject", default="", help="Optional override for fixed reference support subject ID.")
    parser.add_argument("--query-subjects-file", default="", help="Optional override for held-out query subject list.")
    parser.add_argument("--max-subjects", type=int, default=0, help="Evaluate at most N query subjects (0 = all).")
    parser.add_argument("--save-predictions-dir", default="", help="Optional directory to save predicted NIfTI masks.")
    parser.add_argument("--output", default="outputs/eval_schaefer100.json", help="Output JSON path for summary report.")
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

    data_root = resolve_repo_path(args.data_dir or data_cfg["data_dir"])
    image_name = str(data_cfg.get("image_name", "brain.mgz"))
    img_size = int(data_cfg.get("img_size", 256))

    support_subject = args.support_subject or str(infer_cfg.get("fixed_support_subject", ""))
    if not support_subject:
        support_ids = read_subject_list(data_cfg["support_subjects_file"])
        if not support_ids:
            raise ValueError("No support subject ID found in --support-subject or data.support_subjects_file.")
        support_subject = support_ids[0]

    query_file = args.query_subjects_file or data_cfg["query_subjects_file"]
    query_ids = read_subject_list(query_file)
    if args.max_subjects > 0:
        query_ids = query_ids[: int(args.max_subjects)]
    if not query_ids:
        raise ValueError(f"No query subjects found in {query_file}.")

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
        resolve_volume_path(data_root / support_subject / "T1w", image_name),
        resolve_volume_path(data_root / support_subject / "T1w", atlas_spec.name),
        atlas_spec,
        img_size=img_size,
    )

    patch_size = tuple(int(v) for v in infer_cfg.get("patch_size", [128, 128, 128]))
    stride = tuple(int(v) for v in infer_cfg.get("stride", [64, 64, 64]))
    blend = str(infer_cfg.get("blend", "hann"))
    cpu_half = bool(infer_cfg.get("cpu_half", True))
    use_amp = bool(infer_cfg.get("amp", True)) and not args.no_amp

    pred_dir = Path(args.save_predictions_dir) if args.save_predictions_dir else None
    if pred_dir is not None:
        pred_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    macro_dices: list[float] = []
    fg_dices: list[float] = []
    runtimes: list[float] = []

    for idx, subject_id in enumerate(query_ids, start=1):
        query_img = resolve_volume_path(data_root / subject_id / "T1w", image_name)
        query_lbl = resolve_volume_path(data_root / subject_id / "T1w", atlas_spec.name)
        out_nii = (pred_dir / f"{subject_id}_{atlas_spec.key}_pred.nii.gz") if pred_dir is not None else None
        _, metrics = parcellate_volume(
            model=model,
            atlas_spec=atlas_spec,
            query_image_path=query_img,
            support_template=support_template,
            device=device,
            img_size=img_size,
            patch_size=patch_size,
            stride=stride,
            blend=blend,
            amp=use_amp,
            cpu_half=cpu_half,
            query_label_path=query_lbl,
            output_nifti_path=out_nii,
            show_progress=False,
        )
        rows.append({"subject_id": subject_id, **metrics})
        macro_dices.append(float(metrics["macro_dice"]))
        fg_dices.append(float(metrics["foreground_dice"]))
        runtimes.append(float(metrics["elapsed_seconds"]))
        print(
            f"[{idx}/{len(query_ids)}] {subject_id}: macro_dice={metrics['macro_dice']:.4f}, "
            f"fg_dice={metrics['foreground_dice']:.4f}, runtime={metrics['elapsed_seconds']:.2f}s",
            flush=True,
        )

    result = {
        "framework": "BrainMATCH",
        "atlas": {
            "key": atlas_spec.key,
            "name": atlas_spec.name,
            "num_foreground_regions": atlas_spec.num_foreground,
            "num_classes": atlas_spec.num_classes,
        },
        "support_subject": support_subject,
        "num_evaluated_subjects": len(rows),
        "mean_macro_dice": float(np.mean(macro_dices)),
        "std_macro_dice": float(np.std(macro_dices)),
        "mean_foreground_dice": float(np.mean(fg_dices)),
        "mean_runtime_seconds": float(np.mean(runtimes)),
        "per_subject": rows,
        "evaluated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
    }

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(
        f"\n[BrainMATCH] Cohort Mean Macro Dice ({len(rows)} scans): "
        f"{result['mean_macro_dice']:.4f} +/- {result['std_macro_dice']:.4f} "
        f"(mean runtime {result['mean_runtime_seconds']:.2f}s/scan)",
        flush=True,
    )
    print(f"[BrainMATCH] Saved evaluation report to {output_path}", flush=True)


if __name__ == "__main__":
    main()
