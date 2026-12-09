"""Unified end-to-end three-stage BrainMATCH architecture."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from brainmatch.config import load_config, load_torch_checkpoint
from brainmatch.data import AtlasSpec
from brainmatch.ops import bbox_coord_from_metadata, resize_label, warp_label
from brainmatch.stage1_encoder import Stage1AnatomicalEncoder
from brainmatch.stage2_matcher import LinearBidirectionalMatcher
from brainmatch.stage3_decoder import Stage3TargetAtlasDecoder


class BrainMATCH(nn.Module):
    """End-to-end three-stage BrainMATCH framework for support-conditioned 3D brain parcellation.

    Stages:
      1. Stage 1 (24.14M): 3D Swin-FPN anatomical encoder + 3D feature-space registration head.
      2. Stage 2 (6.41M):  Protocol-agnostic 3-layer bidirectional linear transformer matcher.
      3. Stage 3 (54.41M for 100-class Schaefer): Lightweight fusion adapter, multiscale U-Net
         decoder, and atlas-specific prediction head.

    Total active parameters (Schaefer-100): 84.96M (30.55M Stages 1-2 + 54.41M Stage 3).
    """

    def __init__(
        self,
        *,
        stage1_cfg: dict[str, Any] | None,
        stage2_cfg: dict[str, Any] | None,
        stage3_cfg: dict[str, Any] | None,
        atlas_specs: list[AtlasSpec],
        match_grid_size: tuple[int, int, int] = (32, 32, 32),
        support_coord_source: str = "query",
    ) -> None:
        super().__init__()
        self.stage1 = Stage1AnatomicalEncoder(stage1_cfg)
        self.stage2 = LinearBidirectionalMatcher(stage2_cfg)
        self.stage3 = Stage3TargetAtlasDecoder(stage3_cfg or {}, atlas_specs)
        self.match_grid_size = tuple(int(v) for v in match_grid_size)
        self.support_coord_source = str(support_coord_source).lower()

    def parameter_breakdown(self) -> dict[str, int]:
        """Return exact parameter counts for each BrainMATCH stage and sub-module."""
        s1_swin = sum(p.numel() for p in self.stage1.backbone.parameters())
        s1_fpn = (
            sum(p.numel() for p in self.stage1.fpn.parameters())
            + sum(p.numel() for p in self.stage1.fpn_residual_proj.parameters())
            + self.stage1.fpn_residual_scale.numel()
        )
        s1_reg = sum(p.numel() for p in self.stage1.registration_head.parameters())
        s1_total = s1_swin + s1_fpn + s1_reg
        s2_total = sum(p.numel() for p in self.stage2.parameters())
        s3_fusion = sum(p.numel() for p in self.stage3.fusion_adapters.parameters())
        s3_decoder = sum(p.numel() for p in self.stage3.decoder.parameters())
        s3_heads = sum(p.numel() for p in self.stage3.atlas_heads.parameters())
        s3_total = s3_fusion + s3_decoder + s3_heads
        return {
            "stage1_swin": int(s1_swin),
            "stage1_fpn": int(s1_fpn),
            "stage1_registration": int(s1_reg),
            "stage1_total": int(s1_total),
            "stage2_matcher": int(s2_total),
            "stages12_total": int(s1_total + s2_total),
            "stage3_fusion_adapter": int(s3_fusion),
            "stage3_unet_decoder": int(s3_decoder),
            "stage3_atlas_heads": int(s3_heads),
            "stage3_total": int(s3_total),
            "total_active": int(s1_total + s2_total + s3_total),
        }

    def forward(
        self,
        query_image: torch.Tensor,
        support_image: torch.Tensor,
        support_label: torch.Tensor,
        *,
        atlas_key: str,
        crop_start_zyx: torch.Tensor,
        brain_bbox_zyx: torch.Tensor,
        support_crop_start_zyx: torch.Tensor | None = None,
        support_brain_bbox_zyx: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run full Stage 1 -> Stage 2 -> Stage 3 forward pass on a 128^3 crop pair."""
        # Stage 1: Multiscale anatomical encoding and bounded feature-space registration
        s1_out = self.stage1(query_image, support_image)
        query_states = s1_out["query_states"]
        query_fpn = s1_out["query_features"]
        warped_support_fpn = s1_out["warped_support_features"]
        flow = s1_out["flow"]

        # Stage 2: Registration-guided tokenization and bidirectional support-query matching (32^3)
        match_size = self.match_grid_size
        if tuple(query_fpn.shape[-3:]) != match_size:
            query_match = F.interpolate(query_fpn, size=match_size, mode="trilinear", align_corners=False)
            support_match = F.interpolate(warped_support_fpn, size=match_size, mode="trilinear", align_corners=False)
        else:
            query_match = query_fpn
            support_match = warped_support_fpn

        support_label_low = resize_label(support_label, match_size)
        warped_label = warp_label(support_label_low, flow)

        q_coord = bbox_coord_from_metadata(
            crop_start=crop_start_zyx,
            brain_bbox=brain_bbox_zyx,
            feature_size=match_size,
            image_size=tuple(int(v) for v in query_image.shape[-3:]),
            device=query_match.device,
            dtype=query_match.dtype,
        )
        if self.support_coord_source == "support" and support_crop_start_zyx is not None and support_brain_bbox_zyx is not None:
            s_coord = bbox_coord_from_metadata(
                crop_start=support_crop_start_zyx,
                brain_bbox=support_brain_bbox_zyx,
                feature_size=match_size,
                image_size=tuple(int(v) for v in support_image.shape[-3:]),
                device=query_match.device,
                dtype=query_match.dtype,
            )
        else:
            # After registration warping, support features reside in the query coordinate frame.
            s_coord = q_coord

        match_out = self.stage2(
            query_match,
            support_match,
            warped_label,
            query_coord=q_coord,
            support_coord=s_coord,
        )

        # Stage 3: Matcher-guided feature injection and multiscale U-Net decoding
        return self.stage3(query_image, query_states, match_out.enhanced_query_features, atlas_key)

    @classmethod
    def from_checkpoints(
        cls,
        *,
        stage1_checkpoint: str | Path,
        stage2_checkpoint: str | Path,
        stage3_checkpoint: str | Path,
        stage1_config: str | Path | dict[str, Any] | None = None,
        stage2_config: str | Path | dict[str, Any] | None = None,
        stage3_config: str | Path | dict[str, Any] | None = None,
        atlas_specs: list[AtlasSpec] | None = None,
        device: str | torch.device = "cpu",
    ) -> tuple[BrainMATCH, list[AtlasSpec]]:
        """Instantiate BrainMATCH and strictly load Stage-1, Stage-2, and Stage-3 checkpoints."""
        ckpt1 = load_torch_checkpoint(stage1_checkpoint, map_location="cpu")
        ckpt2 = load_torch_checkpoint(stage2_checkpoint, map_location="cpu")
        ckpt3 = load_torch_checkpoint(stage3_checkpoint, map_location="cpu")

        cfg1 = load_config(stage1_config)["model"] if isinstance(stage1_config, (str, Path)) else (stage1_config or ckpt1.get("model_config", {}))
        cfg2 = load_config(stage2_config)["model"] if isinstance(stage2_config, (str, Path)) else (stage2_config or ckpt2.get("model_config", {}))
        cfg3 = load_config(stage3_config)["model"] if isinstance(stage3_config, (str, Path)) else (stage3_config or ckpt3.get("model_config", {}))

        if atlas_specs is None:
            raw_specs = ckpt3.get("atlas_specs")
            if not raw_specs:
                raise ValueError("atlas_specs must be provided or embedded inside the Stage-3 checkpoint.")
            atlas_specs = [
                AtlasSpec(
                    name=str(spec["name"]),
                    key=str(spec["key"]),
                    mapping={int(k): int(v) for k, v in spec["mapping"].items()},
                )
                for spec in raw_specs
            ]

        match_grid = tuple(int(v) for v in cfg2.get("match_grid_size", [32, 32, 32]))
        support_coord_source = str(cfg2.get("support_coord_source", "query"))

        model = cls(
            stage1_cfg=cfg1,
            stage2_cfg=cfg2,
            stage3_cfg=cfg3,
            atlas_specs=atlas_specs,
            match_grid_size=match_grid,
            support_coord_source=support_coord_source,
        )
        model.stage1.load_state_dict(ckpt1["state_dict"], strict=True)
        model.stage2.load_state_dict(ckpt2["state_dict"], strict=True)
        model.stage3.load_state_dict(ckpt3["state_dict"], strict=True)
        model.to(device)
        model.eval()
        return model, atlas_specs
