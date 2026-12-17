#!/usr/bin/env bash
# Recompute the paper's result from the images: features, then the frozen configuration on
# official validation and test, compared with results/test_ledger.jsonl. See README.md.
set -euo pipefail
cd "$(dirname "$0")/.."
uv run python scripts/extract_features.py --cameras trainval
uv run python scripts/extract_features.py --cameras test
uv run python -m iwildcam.pipeline configs/dinov2l_lda_cam.yaml --reproduce
