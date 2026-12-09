#!/usr/bin/env bash
# Project an fsaverage cortical surface parcellation (.annot) into individual conformed
# 256x256x256 (1.0 mm^3) T1-weighted ribbon space via mri_surf2surf and mri_aparc2aseg.
#
# Matches the BrainMATCH reference label generation protocol for surface-defined atlases
# (Yeo-7, Schaefer-100, HCP-MMP, and Brainnetome cortical parcels).
#
# Usage:
#   FREESURFER_HOME=/path/to/freesurfer SUBJECTS_DIR=/path/to/subjects \
#     bash scripts/project_surface_atlas.sh <subject_id> <atlas_name> <lh.annot> <rh.annot> <output.nii.gz>

set -euo pipefail

if [[ $# -lt 5 ]]; then
  echo "Usage: $0 <subject_id> <atlas_name> <lh_fsaverage.annot> <rh_fsaverage.annot> <output_volume.nii.gz>" >&2
  exit 1
fi

SUBJECT_ID="$1"
ATLAS_NAME="$2"
LH_SRC_ANNOT="$3"
RH_SRC_ANNOT="$4"
OUTPUT_VOL="$5"

: "${FREESURFER_HOME:?Please set FREESURFER_HOME to your FreeSurfer installation directory.}"
: "${SUBJECTS_DIR:?Please set SUBJECTS_DIR to your FreeSurfer subjects directory.}"

set +u
# shellcheck disable=SC1091
source "${FREESURFER_HOME}/SetUpFreeSurfer.sh" >/dev/null
set -u

SUBJ_DIR="${SUBJECTS_DIR}/${SUBJECT_ID}"
LH_TRG_ANNOT="${SUBJ_DIR}/label/lh.${ATLAS_NAME}.annot"
RH_TRG_ANNOT="${SUBJ_DIR}/label/rh.${ATLAS_NAME}.annot"

mkdir -p "$(dirname "${OUTPUT_VOL}")"

# Step 1: Spherical cortical surface registration from fsaverage to individual subject surfaces
mri_surf2surf \
  --srcsubject fsaverage \
  --trgsubject "${SUBJECT_ID}" \
  --hemi lh \
  --sval-annot "${LH_SRC_ANNOT}" \
  --tval "${LH_TRG_ANNOT}"

mri_surf2surf \
  --srcsubject fsaverage \
  --trgsubject "${SUBJECT_ID}" \
  --hemi rh \
  --sval-annot "${RH_SRC_ANNOT}" \
  --tval "${RH_TRG_ANNOT}"

# Step 2: Project subject-space surface parcellation into individual 256^3 cortical ribbon volume
mri_aparc2aseg \
  --s "${SUBJECT_ID}" \
  --annot "${ATLAS_NAME}" \
  --old-ribbon \
  --o "${OUTPUT_VOL}"

echo "[BrainMATCH] Projected volumetric parcellation saved to: ${OUTPUT_VOL}"
