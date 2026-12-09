"""BrainMATCH: Support-conditioned 3D volumetric brain MRI parcellation."""

from __future__ import annotations

from brainmatch.config import load_config, load_torch_checkpoint, resolve_repo_path
from brainmatch.data import AtlasSpec
from brainmatch.model import BrainMATCH
from brainmatch.stage1_encoder import FeatureRegistrationHead3D, FPNNeck3D, Stage1AnatomicalEncoder
from brainmatch.stage2_matcher import (
    BidirectionalLinearTransformerLayer,
    KernelizedLinearAttention,
    LinearBidirectionalMatcher,
    MatcherOutput,
)
from brainmatch.stage3_decoder import (
    AtlasPredictionHead3D,
    Stage3TargetAtlasDecoder,
    SwinUNETRDecoder3D,
    make_fusion_adapter,
)

__version__ = "1.0.0"

__all__ = [
    "__version__",
    "AtlasSpec",
    "AtlasPredictionHead3D",
    "BidirectionalLinearTransformerLayer",
    "BrainMATCH",
    "FPNNeck3D",
    "FeatureRegistrationHead3D",
    "KernelizedLinearAttention",
    "LinearBidirectionalMatcher",
    "MatcherOutput",
    "Stage1AnatomicalEncoder",
    "Stage3TargetAtlasDecoder",
    "SwinUNETRDecoder3D",
    "load_config",
    "load_torch_checkpoint",
    "make_fusion_adapter",
    "resolve_repo_path",
]
