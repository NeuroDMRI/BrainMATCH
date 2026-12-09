#!/usr/bin/env bash
# Standardized T1-weighted MRI volumetric preprocessing via FreeSurfer v7.4.1 recon-all.
#
# Generates skull-stripped, bias-field-corrected, conformed 256x256x256 (1.0 mm^3 isotropic, LIA)
# brain volumes (brain.mgz) together with native FreeSurfer volumetric parcellations
# (aseg.mgz, aparc+aseg.mgz, aparc.a2009s+aseg.mgz, wmparc.mgz, ribbon.mgz).
#
# Usage:
#   FREESURFER_HOME=/path/to/freesurfer SUBJECTS_DIR=/path/to/subjects \
#     bash scripts/preprocess_freesurfer.sh <subject_id> <input_t1w.nii.gz> [threads]

set -euo pipefail

if [[ $# -lt 2 ]]; then
  echo "Usage: $0 <subject_id> <input_t1w.nii.gz> [threads]" >&2
  exit 1
fi

SUBJECT_ID="$1"
INPUT_T1W="$2"
THREADS="${3:-4}"

: "${FREESURFER_HOME:?Please set FREESURFER_HOME to your FreeSurfer installation directory.}"
: "${SUBJECTS_DIR:?Please set SUBJECTS_DIR to the output FreeSurfer subjects directory.}"

mkdir -p "${SUBJECTS_DIR}"
set +u
# shellcheck disable=SC1091
source "${FREESURFER_HOME}/SetUpFreeSurfer.sh" >/dev/null
set -u

echo "[BrainMATCH] Running FreeSurfer recon-all for subject=${SUBJECT_ID} (threads=${THREADS})"
recon-all \
  -s "${SUBJECT_ID}" \
  -i "${INPUT_T1W}" \
  -all \
  -openmp "${THREADS}"

echo "[BrainMATCH] Conformed T1w volume ready: ${SUBJECTS_DIR}/${SUBJECT_ID}/mri/brain.mgz"
