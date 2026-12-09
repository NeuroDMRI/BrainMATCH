# BrainMATCH: Data-Efficient Transfer of Brain MRI Atlases Across Cohorts and Protocols

Official code repository for the manuscript **"BrainMATCH enables data-efficient transfer of brain MRI atlases across cohorts and protocols"** (*Bocheng Guo, Xiyuan Zhang, Wei Zhang, Mingrui Sun, Ge Wen, Lequan Yu, and Fan Zhang\**).

**BrainMATCH** is a three-stage volumetric brain parcellation framework that formulates T1-weighted MRI segmentation as support-conditioned anatomical correspondence. By decoupling domain-invariant 3D anatomical representation learning (**Stage 1**), cross-subject support–query matching (**Stage 2**), and atlas-specific volumetric decoding (**Stage 3**), BrainMATCH transfers diverse cortical, subcortical, functional, and multimodal atlas protocols (7 to 360 regions) across cohorts using a single consumer GPU.

```text
Query T1w (128³)    ──► Stage 1: 3D Swin-FPN Encoder ──► H_0..H_4 ({48..768} ch) + F_q (192 ch, 64³)
                                                               │
Support T1w + Label ──► Stage 1: Feature-Space Reg. Head ──────┼──► Stage 2: 3-Layer Bidirectional
                        (bounded flow φ = 6 tanh(·))           │    Linear Transformer Matcher (32³)
                                                               │       └─► E_match (192 ch, 32³)
                                                               ▼
                                    Stage 3: Fusion Adapter (E_match ↑64³ + H_0 → 48 ch)
                                                               │
                                                               ▼
                                    Stage 3: Multiscale SwinUNETR Decoder + Atlas Head
                                                               │
                                                               ▼
                               27-Window Sliding-Window Parcellation (128³, stride 64³, Hann blend)
```

For the full module-by-module architectural specification, see [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

---

## Highlights

- **Three-Stage Decoupled Design**:
  1. **Stage 1 (`brainmatch/stage1_encoder.py`)**: 3D Swin Transformer backbone (`feature_size=48`, `depths=[2,2,6,2]`, `num_heads=[3,6,12,24]`), multiscale 3D Feature Pyramid Network (FPN, 192 channels), and 3-level 3D U-Net feature-space registration head predicting bounded local displacement fields $\varphi = 6.0\tanh(\cdot)$ ($\pm 6$ feature voxels, $\approx \pm 12\text{ mm}$).
  2. **Stage 2 (`brainmatch/stage2_matcher.py`)**: Protocol-agnostic 3-layer Pre-LayerNorm bidirectional linear transformer matcher operating on $32 \times 32 \times 32 = 32{,}768$ tokens with FP32 kernelized linear attention ($\psi(x) = \operatorname{ELU}(x) + 1$, $O(N d^2)$ complexity), high-capacity label embedding table (`2,048 × 192`) with depthwise-separable smoothing, and learned + whole-brain bounding-box positional encoding.
  3. **Stage 3 (`brainmatch/stage3_decoder.py`)**: Lightweight level-0 fusion adapter (`0.21M`), multiscale SwinUNETR U-Net decoder (`54.12M`), and zero-initialized residual atlas-specific prediction head (`0.08M` for 100-class Schaefer).
- **8 Volumetric Atlas Protocols Supported**: Standardized label mappings under `assets/label_maps/benchmark_atlases/` spanning 7 to 360 foreground regions — **Yeo** (7), **Schaefer** (100), **DK** (68), **Destrieux** (148), **HCP-MMP** (360), **Brainnetome** (227), **ASEG** (45), and **wmparc** (113).
- **Fast Single-Pass Whole-Brain Parcellation**: Deterministic 27-window (`128³`, stride `64³`, 3D Hann blending) full-volume segmentation on conformed `256³` (`1.0 mm³`) T1-weighted MRI in tens of seconds on a single RTX 3090 (~480× faster than FreeSurfer `recon-all`).

---

## Quickstart: Bundled Schaefer-100 Example

This repository bundles a self-contained **1-support + 1-query 1.0 mm³ T1-weighted MRI pair** (~3.9 MB) under [`demo_data/schaefer100/`](demo_data/schaefer100/README.md):

- **Support scan**: Subject `100307` (`brain.mgz` + `Schaefer100_cortex.nii.gz`)
- **Query scan**: Subject `101107` (`brain.mgz` + optional reference label for Dice evaluation)

First download the pretrained checkpoints from [GitHub Releases (`v1.0.0`)](https://github.com/GBCWORLDWALKER/BrainMATCH/releases/tag/v1.0.0) (automatically verified via SHA256):

```bash
bash scripts/download_checkpoints.sh
```

Then run full-volume (`256 × 256 × 256`, 27 sliding windows) parcellation in one command:

```bash
bash bin/run_demo_schaefer100.sh
```

Or run `scripts/predict.py` directly (supports either cohort directory layout or arbitrary direct NIfTI/MGZ paths):

```bash
python scripts/predict.py \
  --config configs/brainmatch_schaefer100.yaml \
  --support-id 100307 \
  --query-id 101107 \
  --output-dir outputs/demo_schaefer100 \
  --device cuda
```

### Run on Arbitrary Custom Volumes

```bash
python scripts/predict.py \
  --config configs/brainmatch_schaefer100.yaml \
  --support-image /path/to/support_brain.mgz \
  --support-label /path/to/support_schaefer100.nii.gz \
  --query-image /path/to/query_brain.mgz \
  --skip-gt-eval \
  --output-dir outputs/custom_subject \
  --device cuda
```

Expected output on the bundled Schaefer-100 query scan (`101107`, 100 bilateral cortical parcels):
- **100-Region Macro Dice**: **0.7529** (all 100/100 cortical regions predicted)
- **Foreground Union Dice**: **0.9092**
- Predicted native-space NIfTI volume: `outputs/demo_schaefer100/101107_schaefer100_cortex_pred.nii.gz` (`256 × 256 × 256`, labels `0..100`)

---

## Installation

Python 3.10+ and PyTorch with CUDA support are recommended (verified with Python 3.10, PyTorch 2.5.1+cu121, MONAI 1.5.2):

```bash
conda create -n brainmatch python=3.10 -y
conda activate brainmatch

# Install PyTorch matching your CUDA runtime (example: CUDA 12.1)
pip install torch --index-url https://download.pytorch.org/whl/cu121

# Install dependencies and editable BrainMATCH package
pip install -r requirements.txt
pip install -e .
```

Verify all checkpoints, active parameter counts, and the end-to-end `128³` forward graph:

```bash
python tests/verify_pipeline.py
```

---

## Checkpoints

All pretrained float32 checkpoints are hosted on [GitHub Releases (`v1.0.0`)](https://github.com/GBCWORLDWALKER/BrainMATCH/releases/tag/v1.0.0) with SHA256 checksums in [`checkpoints/SHA256SUMS.txt`](checkpoints/SHA256SUMS.txt). Temporary pretraining supervision heads are discarded as described in the manuscript. Download all checkpoints into `checkpoints/` via:

```bash
bash scripts/download_checkpoints.sh
```

| File | Stage | Size | Description |
|---|---|---:|---|
| `checkpoints/stage1_encoder.pth` | Stage 1 | 97.6 MiB | 3D Swin-FPN anatomical encoder + 3D feature-space registration head |
| `checkpoints/stage2_matcher.pth` | Stage 2 | 24.5 MiB | Protocol-agnostic 3-layer bidirectional linear transformer matcher (`6.41M`) |
| `checkpoints/stage3_schaefer100_5shot.pth` | Stage 3 | 207.6 MiB | 5-shot Schaefer-100 cortical parcellation decoder (`54.41M`, 100 parcels) |
| `checkpoints/stage3_shared_decoder.pth` | Stage 3 | 208.2 MiB | Warm-started multiscale structural decoder (`aparc.a2009s+aseg`, `wmparc`, `ribbon`) |

---

## Preprocessing and Surface-to-Ribbon Atlas Projection

All T1-weighted MRI volumes follow standardized FreeSurfer v7.4.1 `recon-all` conformation to a skull-stripped, bias-field-corrected `256 × 256 × 256` (`1.0 × 1.0 × 1.0 mm³`, LIA orientation) brain volume (`brain.mgz`):

```bash
FREESURFER_HOME=/path/to/freesurfer \
SUBJECTS_DIR=/path/to/subjects \
  bash scripts/preprocess_freesurfer.sh <subject_id> <raw_t1w.nii.gz> 4
```

For cortical parcellations originally defined on the `fsaverage` surface mesh (Yeo, Schaefer, HCP-MMP, and Brainnetome cortical parcels), project annotations into individual `256³` cortical ribbon space using `mri_surf2surf` and `mri_aparc2aseg --old-ribbon`:

```bash
FREESURFER_HOME=/path/to/freesurfer \
SUBJECTS_DIR=/path/to/subjects \
  bash scripts/project_surface_atlas.sh \
    <subject_id> <atlas_name> <lh.fsaverage.annot> <rh.fsaverage.annot> <output_volume.nii.gz>
```

---

## Cohort Evaluation

Evaluate BrainMATCH across a held-out subject split using a fixed reference support scan:

```bash
python scripts/evaluate.py \
  --config configs/brainmatch_schaefer100.yaml \
  --data-dir demo_data/schaefer100/data \
  --support-subject 100307 \
  --query-subjects-file demo_data/schaefer100/splits/query_1subject.txt \
  --output outputs/eval_schaefer100.json \
  --device cuda
```

Expected per-subject directory layout:

```text
<data_dir>/
├── <subject_id_1>/
│   └── T1w/
│       ├── brain.mgz                # FreeSurfer conformed 256³ (1.0 mm³) skull-stripped T1w
│       └── <atlas_name>.nii.gz      # integer parcellation volume (.nii.gz or .mgz)
└── <subject_id_2>/
    └── T1w/
        ├── brain.mgz
        └── <atlas_name>.nii.gz
```

---

## Summary of Paper Benchmarks

Unweighted full-volume macro-averaged foreground Dice across all 8 volumetric atlas protocols (Yeo-7, Schaefer-100, DK-68, Destrieux-148, HCP-MMP-360, Brainnetome-227, ASEG-45, wmparc-113) under five-shot adaptation ($p < 0.001$ vs. strongest baseline in every cohort, two-sided Wilcoxon signed-rank test):

| Method | Source Cohorts Mean (OASIS / MIRIAD / HCP-YA) | Unseen CNP (`n=200`) | Unseen Clinical Cohort (`n=125`) |
|---|---:|---:|---:|
| ANTsSyN | 0.452 ± 0.041 | 0.440 ± 0.032 | 0.445 ± 0.038 |
| SAM3-UNet | 0.523 ± 0.037 | 0.512 ± 0.043 | 0.516 ± 0.041 |
| DINOv3-UNet | 0.631 ± 0.035 | 0.619 ± 0.036 | 0.624 ± 0.045 |
| FastSurfer | 0.693 ± 0.028 | 0.682 ± 0.031 | 0.688 ± 0.038 |
| MedNeXt | 0.697 ± 0.031 | 0.686 ± 0.032 | 0.690 ± 0.037 |
| nnU-Net v2 | 0.706 ± 0.035 | 0.695 ± 0.025 | 0.698 ± 0.033 |
| SwinUNETR | 0.713 ± 0.029 | 0.704 ± 0.022 | 0.708 ± 0.029 |
| **BrainMATCH (Ours)** | **0.749 ± 0.024** | **0.738 ± 0.025** | **0.742 ± 0.023** |

*Per-cohort 8-atlas mean Dice for BrainMATCH on source cohorts: OASIS (`n=100`) **0.753 ± 0.023**, MIRIAD (`n=100`) **0.751 ± 0.017**, and HCP-YA (`n=100`) **0.744 ± 0.026** (vs. SwinUNETR `0.719 ± 0.028`, `0.717 ± 0.033`, and `0.704 ± 0.031`).*

---

## Repository Structure

```text
BrainMATCH/
├── brainmatch/                      # Core Python package (three-stage architecture, data, sliding-window engine)
│   ├── blocks.py                    # Shared 3D ConvNeXt, FPN residual, and GroupNorm utilities
│   ├── ops.py                       # 3D displacement-field warping and whole-brain bbox coordinate encoding
│   ├── stage1_encoder.py            # Stage 1: 3D Swin-FPN anatomical encoder + 3D registration head
│   ├── stage2_matcher.py            # Stage 2: 3-layer bidirectional kernelized linear transformer matcher
│   ├── stage3_decoder.py            # Stage 3: Fusion adapter + SwinUNETR U-Net decoder + atlas-specific head
│   ├── model.py                     # Unified BrainMATCH(nn.Module) combining Stages 1–3
│   ├── data.py                      # NIfTI/MGZ I/O, geometry standardization, intensity z-scoring, label maps
│   ├── inference.py                 # 128³ sliding-window parcellation (stride 64³, Hann blend) & Dice metrics
│   └── config.py                    # YAML/JSON configuration and safe checkpoint loader
├── scripts/
│   ├── predict.py                   # Single-subject full-volume parcellation CLI
│   ├── evaluate.py                  # Cohort evaluation CLI
│   ├── download_checkpoints.sh      # Automated checkpoint downloader from GitHub Releases (with SHA256 check)
│   ├── preprocess_freesurfer.sh     # Standardized FreeSurfer v7.4.1 recon-all preprocessing
│   └── project_surface_atlas.sh     # fsaverage surface-to-ribbon volumetric label projection
├── configs/                         # Stage-1, Stage-2, Schaefer-100, and structural multi-atlas YAML configs
├── assets/label_maps/               # Standardized JSON label maps for all 8 benchmark + 3 structural protocols
├── checkpoints/                     # Pretrained Stage-1, Stage-2, and Stage-3 checkpoints + SHA256SUMS.txt
├── demo_data/schaefer100/           # Bundled 1-support + 1-query Schaefer-100 3D MRI example pair (~3.9 MB)
├── bin/run_demo_schaefer100.sh      # One-command Schaefer-100 quickstart script
├── docs/ARCHITECTURE.md             # Detailed architecture and tensor-shape reference
├── tests/verify_pipeline.py         # Strict checkpoint, parameter-count, and synthetic 128³ forward verification
├── pyproject.toml
├── requirements.txt
└── LICENSE
```

---

## Citation

If you find BrainMATCH useful in your research, please cite our manuscript:

```bibtex
@article{guo2026brainmatch,
  title   = {BrainMATCH enables data-efficient transfer of brain MRI atlases across cohorts and protocols},
  author  = {Guo, Bocheng and Zhang, Xiyuan and Zhang, Wei and Sun, Mingrui and Wen, Ge and Yu, Lequan and Zhang, Fan},
  note    = {Manuscript under review},
  year    = {2026}
}
```

## License

This project is released under the [MIT License](LICENSE).
