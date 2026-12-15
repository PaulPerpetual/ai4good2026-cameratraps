# Crop, Freeze, Vote: camera-trap species classification for new cameras

AI4Good 2026, Group A (camera traps): Paul Grünenwald, Pia dela Paz, Shayan Sooratgar,
Georgios Stratidis, Junjie Wu. Supervisor: Vivien Sainte Fare Garnot.

![Eight camera-trap photographs, one per species, each labelled with its species name and camera id](assets/species_gallery.jpg)

## Overview

Camera traps photograph animals in bursts whenever a motion sensor fires, and someone has to
say which species is in each photo. We classify the 60 species of
[iWildCam 2020](https://arxiv.org/abs/2004.10340) and evaluate on the official
out-of-distribution split: the 46 test cameras never appear in training, as when a field team
puts up a camera at a new site. The course's ResNet-50 baseline loses about a third of its
macro F1 in this setting (0.628 on seen cameras, 0.401 on new ones).

Our method is accurate overall and generalises well to new cameras. It trains no network:

1. **Crop.** MegaDetector v5a finds the animal; we classify a square crop around it, cut from
   the full-resolution photo (whole frame if no box reaches confidence 0.2). Each photo is then
   described by the features of up to three animal crops, averaged with detector-confidence
   weights, for training and prediction alike.
2. **Freeze.** A frozen DINOv2 ViT-L/14 (with registers, 448 px) turns each crop into a
   2048-d feature: class token and mean patch token.
3. **Camera-aware linear discriminant.** A shrinkage LDA whose covariance also counts how
   each species' mean moves from camera to camera, so the classifier relies less on what
   changes with the camera.
4. **Vote.** The photos of a burst vote on its species, each weighted by MegaDetector's
   confidence that it shows an animal; the winner is given to every photo in the burst.

The two LDA settings (shrinkage, camera weight) are chosen on 5 camera-wise cross-validation
folds of the training cameras. The test cameras are scored once, through a ledger
(`results/test_ledger.jsonl`). [PROTOCOL.md](PROTOCOL.md) gives every rule and the reasons.

![The split: 216 training cameras and 32 validation cameras feed the model, which is evaluated on 27,764 images from 46 cameras it has never seen](assets/transfer_task.png)

## Results

Macro F1 over the species present, per image · per burst (after the vote). "New cameras" is the
official OOD test split (46 cameras never seen in training); "seen cameras" is the in-distribution
`random_burst` split, fit and scored with the same frozen settings.

| | official val (32 cameras) | **test, new cameras** | test, seen cameras |
|---|---|---|---|
| ResNet-50 baseline (course starter, 3 seeds) | | 0.405 · 0.515 | 0.618 · 0.712 |
| **Ours (`dinov2l_lda_cam_top3`)** | 0.801 · 0.933 | **0.742 · 0.915** | 0.775 · 0.927 |

Settings (shrinkage 0.01, camera weight 2) were chosen by 5-fold camera-wise CV on the training
cameras (best-crop features: 0.707 · 0.898).

This branch reproduces the final row. The other rows of the paper's tables (other backbones,
classifiers, crop variants) come from the experiments on the `consolidated` branch.

<!-- TODO(Paul): check against the paper's tables. -->

## Install

Python 3.11 or 3.12 and [uv](https://docs.astral.sh/uv/getting-started/installation/).

```bash
git clone https://github.com/PaulPerpetual/ai4good2026-cameratraps
cd ai4good2026-cameratraps
uv sync --extra dev
uv run pytest tests -q        # checks the split, the metrics, the ledger; no data needed
```

On Linux this installs PyTorch 2.7.1 with CUDA 12.8 (NVIDIA driver 570 or newer); elsewhere the default PyPI wheels.

## Verify the paper's numbers (seconds, CPU, no data)

```bash
uv run python -m iwildcam.verify
```

`results/predictions/` holds our prediction for every validation and test photo (new cameras
and seen cameras), with the photo's vote weight. `verify` takes the true species and bursts from the shipped metadata
(`data/metadata.csv.gz`), recomputes macro F1 per image and per burst, and checks the result
against the numbers recorded in `results/test_ledger.jsonl` and `configs/final/`.

## Reproduce from scratch (GPU, about an hour)

This recomputes every feature from the images and checks that validation and test give the
committed numbers.

### Data

1. The images: the iWildCam 2020 archive from
   [Kaggle](https://www.kaggle.com/c/iwildcam-2020-fgvc7) (accept the competition rules first).
   It is large; check your free disk space.
   ```bash
   uv tool install kaggle
   kaggle competitions download -c iwildcam-2020-fgvc7 -p data/
   unzip -q data/iwildcam-2020-fgvc7.zip -d data/iwildcam      # gives data/iwildcam/train/*.jpg
   ```
2. The MegaDetector v5a detections we used, `md-v5a.json`, from this repository's release:
   ```bash
   curl -L -o data/md-v5a.json https://github.com/PaulPerpetual/ai4good2026-cameratraps/releases/download/data-v1/md-v5a.json
   ```
   The pipeline warns if the file's sha256 differs from the one our results were computed with.

The labels, bursts, split and camera folds ship in `data/` (see [data/README.md](data/README.md)).
To keep the images, detections or features elsewhere, set `IWILDCAM_IMAGES`,
`IWILDCAM_DETECTIONS` or `IWILDCAM_FEATURES`.

### Run

```bash
bash scripts/reproduce.sh
```

which runs

```bash
uv run python scripts/extract_features.py --cameras trainval    # DINOv2-L crop features, ~20 min on an L40S
uv run python scripts/extract_features.py --cameras test
uv run python -m iwildcam.pipeline configs/dinov2l_lda_cam.yaml --reproduce
```

`--reproduce` refits the frozen configuration `configs/final/dinov2l_lda_cam_top3.json`,
checks official validation, scores the test cameras (and the in-distribution split) and compares
with the committed results. It prints
both numbers and `REPRODUCED` if they agree within 0.01 macro F1, or exits with an error.
Features are computed in float16, so another GPU or PyTorch build changes a few predictions
and the last digits; `verify` checks the committed predictions exactly. The first run also embeds the extra animal crops for
top-3 pooling and caches them in the feature store.

Without a CUDA GPU the same commands run on CPU, but feature extraction then takes days.

### Choosing the settings again

`uv run python -m iwildcam.pipeline configs/dinov2l_lda_cam.yaml` reruns the
cross-validation over the grid in the YAML file, reports official validation with
camera-bootstrap intervals, and freezes the choice in `configs/final/<name>.json`. Give the
run a new `name:` first: the committed configuration was scored on test and cannot be
overwritten. `--test` scores a new frozen configuration on test, once.

## Repository

```
iwildcam/
  protocol.py     every fixed choice (paths, split, crop rule, k = 3 crops)
  data.py         labelled task, 60 species, the official split (course starter code)
  crops.py        MegaDetector boxes, crop rule, detector confidence
  backbones.py    frozen DINOv2-L
  store.py        feature store: which photos, reading and writing features
  multibox.py     top-3 crop pooling
  folds.py        camera-wise CV folds (data/camera_folds.csv)
  lda.py          plain and camera-aware linear discriminant
  metrics.py      macro F1, detector-weighted burst vote, camera bootstrap
  ledger.py       the only way to read labelled test features
  pipeline.py     select on CV · score test once · reproduce
  verify.py       rescore the committed predictions
scripts/
  extract_features.py   fill the feature store (resumable)
  reproduce.sh          the three commands above
configs/
  dinov2l_lda_cam.yaml  the run: backbone, head, grid
  final/                frozen settings chosen by CV
results/
  runs.jsonl            every pipeline run
  test_ledger.jsonl     every test access and score
  predictions/          per-photo predictions (val, test)
tests/                  split, metrics, ledger, crop pooling, verify
```

**Not in this branch.** The experiments that did not make the final method (background
replacement and SAM cut-outs, copy-paste augmentation, LoRA and full fine-tuning, BioCLIP 2
and DINOv3 backbones, long-tail and calibration follow-ups, the cost of a new camera) are on
the branch [`consolidated`](https://github.com/PaulPerpetual/ai4good2026-cameratraps/tree/consolidated)
under `experiments/`. The ResNet-50 baseline is the course starter code on
[`main`](https://github.com/PaulPerpetual/ai4good2026-cameratraps/tree/main):
`uv run python -m iwildcam.train --config configs/reference.yaml`.

## Who did what

Pia: MegaDetector crops and top-3 pooling. Georgios: the shared feature code and the
camera-aware discriminant. Georgios and Paul: backbone comparison. Paul: detector-weighted burst vote, the protocol, ledger and
pipeline. Shayan: camera-wise folds. Junjie: copy-paste augmentation (on `consolidated`).
<!-- TODO(team): check and complete. -->

## AI use

<!-- TODO(Paul): the course asks for an AI-use section here. Draft: -->
We used Claude (Anthropic) as a coding assistant while writing and reviewing the code in this
repository, and to prepare this submission version (removing the exploratory experiments,
making paths configurable, adding `verify` and `--reproduce`, writing this README). All
results were produced by running the code ourselves.

## Credits

Images: the Wildlife Conservation Society, through the iWildCam competition series.
Sara Beery, Elijah Cole and Arvi Gjoka, *The iWildCam 2020 Competition Dataset*,
[arXiv:2004.10340](https://arxiv.org/abs/2004.10340). The OOD split: Koh et al., *WILDS: A
Benchmark of in-the-Wild Distribution Shifts*, [arXiv:2012.07421](https://arxiv.org/abs/2012.07421).
Species labels and bursts: the 2022 re-annotation of the same photographs. Detector:
MegaDetector v5a (Microsoft AI for Good). Backbone: DINOv2 (Oquab et al., 2023; registers:
Darcet et al., 2024). Starter code, split checks and figures: the AI4Good 2026 course.
