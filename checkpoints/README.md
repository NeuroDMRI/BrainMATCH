# BrainMATCH Pretrained Checkpoints

Pretrained float32 checkpoints for all three stages of **BrainMATCH** are hosted as release assets on [GitHub Releases (`v1.0.0`)](https://github.com/NeuroDMRI/BrainMATCH/releases/tag/v1.0.0). All temporary pretraining supervision heads and duplicate backbone weights have been removed so each checkpoint contains strictly its active architecture weights.

## Download

From the repository root, download all checkpoints and verify SHA256 checksums automatically:

```bash
bash scripts/download_checkpoints.sh
```

Or download only the three checkpoints required for the Schaefer-100 example (`stage1_encoder.pth`, `stage2_matcher.pth`, `stage3_schaefer100_5shot.pth`):

```bash
bash scripts/download_checkpoints.sh demo
```

## Files

| Checkpoint | Stage | Active Modules | Size | Protocol / Scope |
|---|---|---|---:|---|
| `stage1_encoder.pth` | Stage 1 | 3D Swin-FPN + Registration Head | 97.6 MiB | Domain-invariant 3D anatomical encoder & local flow estimator |
| `stage2_matcher.pth` | Stage 2 | 3-Layer Bidirectional Linear Matcher (`6.41M`) | 24.5 MiB | Protocol-agnostic support–query matcher |
| `stage3_schaefer100_5shot.pth` | Stage 3 | Fusion Adapter + U-Net Decoder + Schaefer-100 Head (`54.41M`) | 207.6 MiB | 5-shot Schaefer-100 cortical parcellation (100 parcels / 101 channels) |
| `stage3_shared_decoder.pth` | Stage 3 | Fusion Adapter + Shared U-Net Decoder + Structural Heads (`54.57M`) | 208.2 MiB | Warm-started structural decoder (`aparc.a2009s+aseg`, `wmparc` [185 indexed slots; 68 DK cortical gray-matter IDs masked out in training loss so 113 non-cortical classes are supervised], `ribbon`) |

## Integrity Verification

Verify downloaded files against `SHA256SUMS.txt`:

```bash
cd checkpoints && sha256sum -c SHA256SUMS.txt
```

Verify strict PyTorch loading and end-to-end `128³` forward execution from the repository root:

```bash
python tests/verify_pipeline.py
```
