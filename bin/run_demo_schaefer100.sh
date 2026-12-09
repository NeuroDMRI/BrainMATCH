#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

PYTHON_BIN="${PYTHON_BIN:-python}"
DEVICE="${DEVICE:-cuda}"
OUTPUT_DIR="${OUTPUT_DIR:-outputs/demo_schaefer100}"

exec "${PYTHON_BIN}" scripts/predict.py \
  --config configs/brainmatch_schaefer100.yaml \
  --support-id 100307 \
  --query-id 101107 \
  --output-dir "${OUTPUT_DIR}" \
  --device "${DEVICE}" \
  "$@"
