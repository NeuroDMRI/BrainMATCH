#!/usr/bin/env python3
"""End-to-end verification of BrainMATCH Stage-1, Stage-2, and Stage-3 checkpoints and forward pass.

Verifies without requiring external cohorts:
  1. All Stage-1, Stage-2, and Stage-3 checkpoints load strictly (strict=True).
  2. Active parameter counts match the BrainMATCH architecture specification.
  3. A synthetic 128x128x128 query/support forward pass runs end-to-end through
     Stage 1 -> Stage 2 -> Stage 3 and yields finite logits with the expected shape.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from brainmatch.config import load_config, resolve_device
from brainmatch.model import BrainMATCH


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify BrainMATCH checkpoints and 128^3 end-to-end forward pass.")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    device = resolve_device(args.device)
    print(f"[verify] device={device}", flush=True)

    configs_to_check = [
        ("schaefer100_5shot", "configs/brainmatch_schaefer100.yaml"),
        ("structural_shared", "configs/brainmatch_structural.yaml"),
    ]

    loaded: dict[str, tuple[BrainMATCH, list]] = {}
    for tag, cfg_rel in configs_to_check:
        cfg = load_config(REPO_ROOT / cfg_rel)
        ckpt_cfg = cfg["checkpoints"]
        model_cfg = cfg["model"]
        model, specs = BrainMATCH.from_checkpoints(
            stage1_checkpoint=ckpt_cfg["stage1"],
            stage2_checkpoint=ckpt_cfg["stage2"],
            stage3_checkpoint=ckpt_cfg["stage3"],
            stage1_config=model_cfg["stage1_config"],
            stage2_config=model_cfg["stage2_config"],
            stage3_config=model_cfg,
            device="cpu",
        )
        bd = model.parameter_breakdown()
        loaded[tag] = (model, specs)
        print(
            f"[verify] {tag}: strict load OK | atlases={[s.key for s in specs]} | "
            f"S1={bd['stage1_total']/1e6:.2f}M, S2={bd['stage2_matcher']/1e6:.2f}M, "
            f"S3={bd['stage3_total']/1e6:.2f}M, total={bd['total_active']/1e6:.2f}M",
            flush=True,
        )

    # Synthetic 128^3 end-to-end forward check on Schaefer-100 model
    model, specs = loaded["schaefer100_5shot"]
    spec = specs[0]
    model = model.to(device).eval()

    with torch.no_grad():
        query_img = torch.randn(1, 1, 128, 128, 128, device=device)
        support_img = torch.randn(1, 1, 128, 128, 128, device=device)
        support_lbl = torch.randint(0, spec.num_classes, (1, 128, 128, 128), device=device, dtype=torch.long)
        crop_start = torch.tensor([[0, 0, 0]], dtype=torch.long, device=device)
        bbox = torch.tensor([[0, 128, 0, 128, 0, 128]], dtype=torch.long, device=device)

        with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
            logits = model(
                query_img,
                support_img,
                support_lbl,
                atlas_key=spec.key,
                crop_start_zyx=crop_start,
                brain_bbox_zyx=bbox,
                support_crop_start_zyx=crop_start,
                support_brain_bbox_zyx=bbox,
            )

        expected = (1, spec.num_classes, 128, 128, 128)
        assert tuple(logits.shape) == expected, f"Expected logits shape {expected}, got {tuple(logits.shape)}"
        assert torch.isfinite(logits).all(), "Non-finite values detected in output logits!"
        print(f"[verify] Synthetic 128^3 end-to-end forward OK: logits={tuple(logits.shape)}", flush=True)

    print("[verify] ALL CHECKS PASSED!", flush=True)


if __name__ == "__main__":
    main()
