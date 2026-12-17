<h1 align="center">Camera-Trap Species Classification with MegaDetector Crops, Frozen DINOv2 Features and Camera-Aware LDA</h1>

<p align="center">
  <strong>Paul Grünenwald &emsp; Pia dela Paz &emsp; Shayan Sooratgar &emsp; Georgios Stratidis &emsp; Junjie Wu</strong><br>
  Department of Informatics, University of Zurich<br>
  <em>AI4Good, Fall 2026 (Group A)</em>
</p>

<p align="center">
  <a href="#overview">Overview</a> &nbsp; / &nbsp;
  <a href="#results">Results</a> &nbsp; / &nbsp;
  <a href="#quickstart">Quickstart</a> &nbsp; / &nbsp;
  <a href="#reproduce-from-scratch">Reproduce from scratch</a> &nbsp; / &nbsp;
  <a href="PROTOCOL.md">Evaluation protocol</a>
</p>

![MegaDetector crops zebra photos, DINOv2 encodes each crop, and camera-aware LDA predicts the species. A weighted vote assigns Grévy’s zebra to the burst.](assets/ai4g_pipeline.png)

<p align="center"><em>Figure 1. Each frame contributes one species prediction. Frames with stronger animal detections carry more weight in the final vote.</em></p>

## Overview

Camera-trap classifiers often lose accuracy at new locations. We study how well
a classifier trained on 60 species from iWildCam 2020 generalises to unseen
cameras without fine-tuning a neural network.

Our pipeline assigns one species label to each burst in four steps.

1. **Detect animals.** MegaDetector v5a selects up to three animal boxes per photo
   with confidence of at least 0.2. If none qualify, we use the whole photo.
2. **Combine crop features.** Frozen DINOv2-L encodes each 448 × 448 crop as a
   2,048-dimensional vector. During both training and prediction, we average these
   vectors using the detection confidences as weights.
3. **Classify each photo.** Camera-aware linear discriminant analysis (LDA) gives
   less weight to features that vary across cameras for the same species.
   We use camera IDs only during training.
4. **Vote across the burst.** Each photo votes for its predicted species, weighted
   by the highest animal detection confidence in that photo. If all weights are
   zero, each photo gets one vote. The winning label applies to the entire burst.

## Results

After burst voting, our pipeline achieved a test macro-F1 of **0.927 on seen cameras**
and **0.915 on unseen cameras**. ResNet-50 scored 0.712 and 0.515, respectively.

Test macro-F1:

| Model | Unseen cameras (OOD), per image | Unseen cameras (OOD), per burst | Seen cameras (ID), per image | Seen cameras (ID), per burst |
|:---|---:|---:|---:|---:|
| ResNet-50 baseline | 0.405 | 0.515 | 0.618 | 0.712 |
| **Ours** | **0.742** | **0.915** | **0.775** | **0.927** |

*Per image* scores each photo's own prediction. *Per burst* scores the photos after the
detector-weighted burst vote, which gives every photo in a burst the burst's winning species.
The OOD test covers 46 cameras excluded from training. The ID test uses new bursts
from familiar cameras. The baseline is the mean of three runs.

## Quickstart

Verify our scores on a CPU using the [saved predictions](results/predictions/).
You need Git, Python 3.11 or 3.12 and [uv](https://docs.astral.sh/uv/getting-started/installation/).
No image download is required.

~~~bash
git clone --branch submission https://github.com/PaulPerpetual/ai4good2026-cameratraps
cd ai4good2026-cameratraps
uv sync --extra dev
uv run python -m iwildcam.verify
~~~

Expect **three rows marked `OK`** for OOD validation, OOD test and ID test.
Each row checks our model’s macro-F1 before and after burst voting.
The ResNet-50 scores are included for comparison only.

Optional tests run with `uv run pytest tests -q`.

Appendix only: the target-camera label study (Section 4.5, Appendix B) is not part of the final method; `uv run python experiments/new_camera/verify.py` checks its numbers ([details](experiments/new_camera/)).

## Reproduce from scratch

After setup, run the final pipeline from the original photos and the included
MegaDetector detections. The first run downloads DINOv2 weights. We recommend
a CUDA GPU because extracting features on a CPU can take days.

### 1. Get the images

Accept the [iWildCam 2020 competition rules](https://www.kaggle.com/c/iwildcam-2020-fgvc7)
and download the archive. Extract it so that the photos are in
`data/iwildcam/train/`. If you already have the JPEGs, set `IWILDCAM_IMAGES`
to the folder containing them. The [metadata and MegaDetector detections](data/README.md)
are included.

With Kaggle credentials configured, you can download and extract the archive from the terminal:

~~~sh
uvx --from kaggle kaggle competitions download -c iwildcam-2020-fgvc7 -p data
uv run python -m zipfile -e data/iwildcam-2020-fgvc7.zip data/iwildcam
~~~

### 2. Extract features and fit the classifier

On systems with Bash, run:

~~~sh
bash scripts/reproduce.sh
~~~

Alternatively, run the same steps in PowerShell or a Unix shell:

~~~sh
uv run python scripts/extract_features.py --cameras trainval
uv run python scripts/extract_features.py --cameras test
uv run python -m iwildcam.pipeline configs/dinov2l_lda_cam.yaml --reproduce
~~~

The pipeline fits the classifier using the [final settings](configs/final/dinov2l_lda_cam_top3.json)
and compares the new scores with the recorded results. A successful run prints
**REPRODUCED**. You can resume interrupted feature extraction.

## AI use

We used Claude (Anthropic) to help write and review code and prepare the submission
branch. We used Codex (OpenAI) to revise the README and check the setup instructions.
The team ran the experiments that produced the reported results.

## Acknowledgements

We thank Vivien Sainte Fare Garnot for supervising this project and the AI4Good
teaching team for the starter code and split checks.

We use Wildlife Conservation Society images from [iWildCam 2020](https://arxiv.org/abs/2004.10340),
the 2022 re-annotations and the [WILDS](https://arxiv.org/abs/2012.07421) camera split.
Our pipeline uses MegaDetector v5a (Microsoft AI for Good) and DINOv2 with registers
(Oquab et al., 2023 and Darcet et al., 2024).
