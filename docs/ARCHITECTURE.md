# BrainMATCH Architecture Specification

This document details the exact three-stage architecture implemented in `brainmatch/`, matching Figure 6 and the **Methods** section of *"BrainMATCH transfers diverse brain atlases across MRI cohorts with few labeled scans"*.

---

## End-to-End Tensor Flow (`128 × 128 × 128` Crop Pair)

| Stage | Module | Inputs | Output Tensor(s) |
|---|---|---|---|
| **Stage 1a** | `Stage1AnatomicalEncoder.backbone` (3D Swin Transformer) | Query / Support crop `(B, 1, 128, 128, 128)` | 5 multiscale states $H_0..H_4$: `(48, 64³)`, `(96, 32³)`, `(192, 16³)`, `(384, 8³)`, `(768, 4³)` |
| **Stage 1b** | `Stage1AnatomicalEncoder.fpn` (3D FPN Neck) | $H_0..H_4$ | $F_q, F_s \in \mathbb{R}^{B \times 192 \times 64 \times 64 \times 64}$ |
| **Stage 1c** | `FeatureRegistrationHead3D` (3-level 3D U-Net) | $[F_q, F_s, \lvert F_q - F_s\rvert, F_q \odot F_s]$ at `64³` | Bounded flow $\varphi = 6.0\tanh(\cdot) \in \mathbb{R}^{B \times 3 \times 64^3}$; warped $F_s^* = F_s \circ \varphi$ |
| **Stage 2a** | Deformation-Guided Tokenization (`32³`) | $F_q, F_s^*$ (trilinear $\to 32^3$), warped integer label $\tilde{Y}_s$ (nearest $\to 32^3$), shared query bbox coords $P_q$ | Query tokens $Q_0 = \mathrm{Proj}_q(F_q) + P_q$, Support memory $M_s = \mathrm{Proj}_s(F_s^*) + \mathrm{Smooth}(\mathrm{Emb}(\tilde{Y}_s)) + P_q$ (`32,768 × 192`) |
| **Stage 2b** | `LinearBidirectionalMatcher` (3 Bidirectional Layers) | $(Q_0, M_s)$ | Support-conditioned evidence volume $E_{\text{match}} \in \mathbb{R}^{B \times 192 \times 32 \times 32 \times 32}$ |
| **Stage 3a** | `make_fusion_adapter` (Level-0 Injection) | $\mathrm{Up}_{64^3}(E_{\text{match}})$ (`192 × 64³`) $\oplus H_0$ (`48 × 64³`) | Fused level-0 state $H_0' \in \mathbb{R}^{B \times 48 \times 64 \times 64 \times 64}$ |
| **Stage 3b** | `SwinUNETRDecoder3D` (Shared U-Net Decoder) | Query crop + $[H_0', H_1, H_2, H_3, H_4]$ | Full-resolution decoded features `(B, 48, 128, 128, 128)` |
| **Stage 3c** | `AtlasPredictionHead3D` | Full-resolution decoded features | Class logits `(B, C, 128, 128, 128)` |

---

## Stage-by-Stage Architectural Details

### Stage 1: 3D Swin-FPN Anatomical Encoder & Feature-Space Registration Head (`brainmatch/stage1_encoder.py`)

- **3D Swin Transformer Backbone**:
  - `in_chans=1`, `embed_dim=48`, `patch_size=(2,2,2)`, `window_size=(7,7,7)`, `depths=(2,2,6,2)`, `num_heads=(3,6,12,24)`, `mlp_ratio=4.0`, `qkv_bias=True`, `patch_norm=False`, `normalize=True`.
  - Produces five hierarchical feature maps with channel widths `{48, 96, 192, 384, 768}` at spatial resolutions `{64³, 32³, 16³, 8³, 4³}`.
- **Multiscale 3D FPN Neck (`FPNNeck3D`)**:
  - Lateral `1×1×1` projections from all five Swin scales to `192` channels, top-down trilinear fusion, 3 depthwise-separable 3D residual blocks per level, bottom-up refinement, multiscale averaging, and identity-expanded level-0 residual connection (`fpn_residual_scale`).
- **3D Feature-Space Registration Head (`FeatureRegistrationHead3D`)**:
  - Projects $F_q$ and $F_s$ (`192 → 48` via `1×1×1` Conv + GroupNorm + GELU), builds the four-way pair representation `[fixed, moving, |fixed - moving|, fixed * moving]` (`192` channels), and runs a 3-level 3D U-Net (`48 → 96 → 192 → 96 → 48`) predicting $\varphi = 6.0\tanh(\cdot)$ (limiting local deformation to $\pm 6$ feature voxels, approximately $\pm 12\text{ mm}$).

### Stage 2: Bidirectional Linear Transformer Matcher (`brainmatch/stage2_matcher.py`)

- **Class-Agnostic Support Label Encoding**:
  - Integer warped support labels $\tilde{Y}_s$ are nearest-neighbor downsampled to `32³`, embedded via a high-capacity learnable lookup table `nn.Embedding(2048, 192)`, and smoothed by a `3×3×3` depthwise-separable block (`DWConv3d(192) → GroupNorm(8, 192) → GELU → Conv3d(192→192, k=1)`).
- **Hybrid 3D Positional Encoding**:
  - Sum of a learnable 3D tensor `pos_embed` `(1, 192, 16, 32, 32)` (trilinearly interpolated to `32³`) and a whole-brain bounding-box coordinate MLP (`Conv3d(3→192, k=1) → GELU → Conv3d(192→192, k=1)`) operating on crop voxel coordinates normalized to `[-1, 1]` inside the subject's non-zero brain mask bounding box and clipped to `[-1.5, 1.5]`. After registration warping, query and warped support share the query coordinate grid $P_q$.
- **Saved vs. Routed Parameters**: `stage2_matcher.pth` stores 6.41M parameters including auxiliary projection modules (`decoded_proj`, `s_value_proj`, and `s_refined_value_proj`) used by the Stage 2 training heads as well as the final layer's support-stream update block; Stage 3 consumes only `enhanced_query_features`.
- **3-Layer Pre-LayerNorm Bidirectional Linear Transformer**:
  - `num_layers=3`, `num_heads=8`, `match_dim=192` (per-head dimension $d_h = 24$), `value_dim=48`, `mlp_ratio=2.0`.
  - Each layer updates the query stream (`Query Self-Attn → Q-to-S Cross-Attn → Query MLP`) followed by a damped support-stream update scaled by `two_way_scale = 0.10` (`Support Self-Attn → S-to-Q Cross-Attn → Support MLP`).
  - Attention uses kernelized linear attention in 32-bit floating-point precision (autocast disabled inside the kernel step):

    $$\mathrm{LinAttn}(Q, K, V) = \frac{\psi(Q)\bigl(\psi(K)^\top V\bigr)}{\psi(Q)\sum_{j=1}^{N}\psi(K_j) + \varepsilon}, \qquad \psi(x) = \mathrm{ELU}(x) + 1$$

    reducing complexity over $N = 32{,}768$ tokens from $O(N^2 d)$ to $O(N d^2)$.

### Stage 3: Matcher-Guided Target-Atlas Decoder (`brainmatch/stage3_decoder.py`)

- **Lightweight Fusion Adapter (`0.21M`)**:
  - Trilinearly upsamples $E_{\text{match}}$ (`192 × 32³ → 192 × 64³`), concatenates with $H_0$ (`48 × 64³ → 240 × 64³`), and applies `Conv3d(240→192, k=1) → GroupNorm → GELU → ConvNeXtBlock3D(192, exp=2) → Conv3d(192→48, k=1) → GroupNorm → GELU`.
- **Multiscale U-Net Decoder (`54.12M`)**:
  - Standard 3D SwinUNETR U-Net encoder/decoder skip blocks (`encoder1..4`, `encoder10`, `decoder5..1` with instance normalization and residual blocks) decoding the fused $H_0'$ together with $H_1..H_4$ and full-resolution query image skips.
- **Atlas-Specific Prediction Head (`0.08M` for Schaefer-100)**:
  - `Conv3d(48→48, k=3) → GroupNorm → GELU → ConvNeXtBlock3D(48, exp=2)` with zero-initialized scalar residual gate `adapter_scale`, followed by a `1×1×1` classification convolution producing `C` output channels.

---

## Full-Volume Sliding-Window Parcellation (`brainmatch/inference.py`)

1. Input T1-weighted MRI (`brain.mgz`, conformed `256 × 256 × 256`, `1.0 mm³`, LIA) is z-score normalized exclusively over non-zero brain voxels ($v > 0$) and clipped to `[-5.0, 5.0]`.
2. Paired `128 × 128 × 128` patches are extracted at identical grid coordinates `(z, y, x)` across 27 overlapping windows (`64³` stride) from query and fixed reference support volumes.
3. Softmax class probabilities from each window are accumulated with a separable 3D Hann window (clamped at `0.05`), normalized, argmax-decoded, masked by the query brain mask, and mapped back to original atlas label IDs and native NIfTI geometry.
