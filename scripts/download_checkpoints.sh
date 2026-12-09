#!/usr/bin/env bash
# Download pretrained BrainMATCH checkpoints from GitHub Releases (v1.0.0)
# and verify SHA256 checksums automatically.
#
# Usage:
#   bash scripts/download_checkpoints.sh            # download all checkpoints
#   bash scripts/download_checkpoints.sh demo       # download Stage 1 + Stage 2 + Schaefer-100 only

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
CKPT_DIR="${REPO_ROOT}/checkpoints"
RELEASE_TAG="${BRAINMATCH_RELEASE_TAG:-v1.0.0}"
BASE_URL="${BRAINMATCH_RELEASE_URL:-https://github.com/GBCWORLDWALKER/BrainMATCH/releases/download/${RELEASE_TAG}}"

MODE="${1:-all}"
if [[ "${MODE}" == "demo" ]]; then
  FILES=(
    "stage1_encoder.pth"
    "stage2_matcher.pth"
    "stage3_schaefer100_5shot.pth"
  )
else
  FILES=(
    "stage1_encoder.pth"
    "stage2_matcher.pth"
    "stage3_schaefer100_5shot.pth"
    "stage3_shared_decoder.pth"
  )
fi

mkdir -p "${CKPT_DIR}"

download_file() {
  local url="$1"
  local dst="$2"
  if command -v curl >/dev/null 2>&1; then
    curl -fL --retry 3 --progress-bar -o "${dst}.part" "${url}"
  elif command -v wget >/dev/null 2>&1; then
    wget -q --show-progress -O "${dst}.part" "${url}"
  else
    echo "Error: neither curl nor wget is available." >&2
    exit 1
  fi
  mv -f "${dst}.part" "${dst}"
}

for fname in "${FILES[@]}"; do
  target="${CKPT_DIR}/${fname}"
  if [[ -f "${target}" ]]; then
    echo "[BrainMATCH] Already exists: checkpoints/${fname}"
    continue
  fi
  echo "[BrainMATCH] Downloading ${fname} from ${BASE_URL}/${fname} ..."
  download_file "${BASE_URL}/${fname}" "${target}"
done

if [[ -f "${CKPT_DIR}/SHA256SUMS.txt" ]] && command -v sha256sum >/dev/null 2>&1; then
  echo "[BrainMATCH] Verifying SHA256 checksums..."
  (
    cd "${CKPT_DIR}"
    if [[ "${MODE}" == "demo" ]]; then
      grep -E 'stage1_encoder\.pth|stage2_matcher\.pth|stage3_schaefer100_5shot\.pth' SHA256SUMS.txt | sha256sum -c -
    else
      sha256sum -c SHA256SUMS.txt
    fi
  )
fi

echo "[BrainMATCH] Checkpoints ready in ${CKPT_DIR}"
