"""The data protocol: every fixed choice that makes our numbers comparable, in one place.

PROTOCOL.md explains each choice and where it was decided. Code imports these names; it does
not restate them. Changing a value here is a protocol change: note it in PROTOCOL.md.
"""
from __future__ import annotations

import os
from pathlib import Path

# ---------------------------------------------------------------------------------------
# Where things live. By default everything sits inside the repository:
#
#   data/iwildcam/train/   the full-resolution JPEGs from the Kaggle archive (its train/ folder)
#   data/md-v5a.json.gz    MegaDetector v5a detections for those JPEGs (shipped, gzipped)
#   features/              the feature store (scripts/extract_features.py writes it)
#
# Each can be moved with an environment variable. On the course GPU node, setting
# IWILDCAM_GROUP=/zfs/ai4good/groups/camera-traps gives the layout we used there.
# ---------------------------------------------------------------------------------------
REPO = Path(__file__).resolve().parent.parent
_GROUP = os.environ.get("IWILDCAM_GROUP")


def _where(variable: str, local: Path, on_group: str) -> Path:
    if variable in os.environ:
        return Path(os.environ[variable]).expanduser()
    return Path(_GROUP) / on_group if _GROUP else local


ORIGINALS = _where("IWILDCAM_IMAGES", REPO / "data" / "iwildcam" / "train", "raw/train")
DETECTIONS = _where("IWILDCAM_DETECTIONS", REPO / "data" / "md-v5a.json.gz",
                    "pdelap-background-20261018/data/md-v5a.json")
FEATURE_STORE = _where("IWILDCAM_FEATURES", REPO / "features", "features")
TEST_LEDGER = REPO / "results" / "test_ledger.jsonl"
PREDICTIONS = REPO / "results" / "predictions"
CAMERA_FOLDS = REPO / "data" / "camera_folds.csv"
# sha256 of the (decompressed) detections JSON every committed result was computed with
# (Pia's md-v5a.json, 84,630,569 bytes). Not the `boxes_sha256` in older store manifests,
# which hashes the array of crop boxes.
DETECTIONS_SHA256 = "05072391515f03b828a58bf87e03dddad81cceb8bcb9bfa282ab3d1b7277c7ee"

# ---------------------------------------------------------------------------------------
# Split. The official out-of-distribution split: 216 train / 32 val / 46 test cameras.
# ---------------------------------------------------------------------------------------
SPLIT = "official_ood"
N_CV_FOLDS = 5                # camera-wise cross-validation inside the training cameras
CV_SEED = 0

# ---------------------------------------------------------------------------------------
# Animal crop. Most confident MegaDetector v5a animal box with confidence >= 0.2, made
# square in pixels, 15% padding per side, shifted to stay inside the frame, cut from the
# original. Below 0.2 (or no box): the whole frame.
# ---------------------------------------------------------------------------------------
DETECTOR = "md5a"
TOP_K_CROPS = 3
MIN_DETECTION_CONFIDENCE = 0.2
CROP_PADDING = 0.15
CROP_RULE = ("most confident MegaDetector v5a animal box if conf >= 0.2, squared in pixels, "
             "padded 15% per side, shifted inside the frame, cut from the original; else whole frame")

# ---------------------------------------------------------------------------------------
# Scoring. Macro F1 over the species present in the evaluated set, per image and after
# the detector-weighted burst vote.
# ---------------------------------------------------------------------------------------
N_SPECIES = 60
