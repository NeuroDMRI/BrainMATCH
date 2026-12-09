# Schaefer-100 Example Data (1 Support + 1 Query)

This directory contains a lightweight, self-contained 1.0 mm isotropic 3D T1-weighted MRI pair (~3.9 MB total) for running BrainMATCH on the **Schaefer-100 cortical parcellation** protocol (100 bilateral cortical parcels + background = 101 channels).

## Contents

| Role | Subject ID | Files | Geometry / Resolution |
|---|---|---|---|
| **Support** (reference scan) | `100307` | `data/100307/T1w/brain.mgz`, `Schaefer100_cortex.nii.gz` | `256 × 256 × 256`, `1.0 mm³` isotropic (FreeSurfer conformed LIA) |
| **Query** (held-out scan) | `101107` | `data/101107/T1w/brain.mgz`, `Schaefer100_cortex.nii.gz` (optional reference GT for Dice evaluation) | `256 × 256 × 256`, `1.0 mm³` isotropic (FreeSurfer conformed LIA) |

## Quickstart

From the repository root:

```bash
bash bin/run_demo_schaefer100.sh
```

Or invoke `scripts/predict.py` directly:

```bash
python scripts/predict.py \
  --config configs/brainmatch_schaefer100.yaml \
  --support-id 100307 \
  --query-id 101107 \
  --output-dir outputs/demo_schaefer100 \
  --device cuda
```

Outputs written to `outputs/demo_schaefer100/`:
- `101107_schaefer100_cortex_pred.nii.gz` — native-space `256 × 256 × 256` NIfTI parcellation with Schaefer-100 parcel IDs (`0..100`)
- `101107_schaefer100_cortex_metrics.json` — runtime, 100-region macro-averaged foreground Dice, foreground union Dice, and per-region Dice summary statistics
