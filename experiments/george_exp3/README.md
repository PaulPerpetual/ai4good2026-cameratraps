# George: feature extraction and the camera-aware classifier

George's part of the project is the step from an animal crop to a species: **which frozen
backbone turns the crop into features, and which classifier turns the features into a
species.** The team's answer is **frozen DINOv2-L at 448 px + the camera-aware linear
discriminant**. This folder and [`../george_followup`](../george_followup) hold how that was
built and chosen, and what else was tried.

Macro F1 throughout, always as **per image · per burst** (per burst = Paul's
detector-weighted burst vote). **OOD** = the 46 official test cameras, never seen in training.
**ID** = the `random_burst` split, where test photos come from cameras also seen in training.

## 1. The final method

```
photo ──► MegaDetector v5a crop ──► DINOv2-L, frozen, 448 px ──► 2048 features ──► camera-aware LDA ──► burst vote
          iwildcam/crops.py         iwildcam/backbones.py                          iwildcam/lda.py      iwildcam/metrics.py
```

The method lives in the team's shared code, not here; run it with the team pipeline
(`uv run python -m iwildcam.pipeline configs/pipeline/dinov2l_lda_cam.yaml`, see
[PROTOCOL.md](../../PROTOCOL.md)). George wrote `iwildcam/lda.py`, the crop code in
`iwildcam/crops.py` and the burst vote's implementation in `iwildcam/metrics.py`; his scripts
import them rather than keep their own copies.

**Features.** The crop (most confident animal box with confidence ≥ 0.2, squared, 15% padding,
cut from the full-resolution photo; the whole photo below 0.2) is squashed to 448 × 448 and
passed through DINOv2 ViT-L/14 with registers, frozen. The feature vector is the class token
and the mean of the patch tokens, 2 × 1024 = 2048 numbers.

**Camera-aware linear discriminant.** Features are standardised; each species gets a centre,
its mean feature vector, with every burst counting once. A photo goes to the species with the
highest linear score, measured against the within-species covariance Σ. Two changes to Σ:
it is shrunk towards a scaled identity, and it gets `camera_weight` × the covariance of
species-by-camera mean shifts added:

    Σ' = (1 − shrinkage) Σ + shrinkage · tr(Σ)/d · I + camera_weight · Σ_camera

so directions along which a species' photos move from camera to camera count as noise. Camera
IDs are used only when fitting. Closed form, no training loop. Final setting: **shrinkage 0.01,
camera weight 2**, chosen by mean per-image macro F1 over the team's 5 camera-wise folds of the
training cameras (`configs/final/dinov2l_lda_cam.json`).

| Final configuration (single best crop) | per image · per burst | where the number comes from |
|---|---|---|
| CV, held-out training cameras | 0.707 · 0.898 | team pipeline, 2026-11-22 (`configs/final/dinov2l_lda_cam.json`); also `../george_followup/heads.py --heads lda` |
| Validation, 32 cameras | 0.795 · 0.933 | same |
| **Test, OOD** | **0.741 · 0.913** | `../george_followup/efficiency_accuracy.py`, row `dinov2l 448px crop`, scored 2026-11-26 |
| **Test, ID** | **0.774 · 0.926** | same |

The test numbers are not yet in the team's test ledger (`results/test_ledger.jsonl`). The
team's final run will use up to three crops per photo at prediction time (PROTOCOL.md §2);
these numbers are for the single best crop.

## 2. How it was chosen

All in [`../george_followup`](../george_followup); every approach also ran with ResNet-50 as the baseline.

**Backbone and input size** (`efficiency_accuracy.py`; test, settings chosen on held-out
training cameras). DINOv2-L is the best backbone at every size; going from 224 to 448 px
changes per-image OOD F1 by 1.5 points or less for every backbone (ResNet-50 −1.5,
DINOv2-S +0.6, DINOv2-B +1.1, DINOv2-L −0.1).

| Backbone, px (crop) | OOD | ID |
|---|---|---|
| MobileNetV3 224 | 0.531 · 0.723 | 0.600 · 0.820 |
| ResNet-50 224 / 448 | 0.543 · 0.738 / 0.528 · 0.765 | 0.604 · 0.803 / 0.628 · 0.799 |
| DINOv2-S 224 / 448 | 0.656 · 0.872 / 0.662 · 0.846 | 0.677 · 0.850 / 0.696 · 0.867 |
| DINOv2-B 224 / 448 | 0.699 · 0.898 / 0.710 · 0.892 | 0.721 · 0.911 / 0.738 · 0.892 |
| DINOv2-L 224 / 448 | 0.742 · 0.905 / 0.741 · 0.913 | 0.769 · 0.915 / 0.774 · 0.926 |

Crop vs whole photo: the crop wins for every backbone and size (DINOv2-L 448, OOD: whole photo
0.704 · 0.858).

**Classifier** (`heads.py`; same DINOv2-L crop features, settings chosen on the team's CV
folds, test not used). Validation is reported after the choice, not used for it.

| Classifier | CV per image | Validation |
|---|---|---|
| **Camera-aware LDA** | **0.707** | **0.795 · 0.933** |
| One-hidden-layer network (3 seeds) | 0.686 | 0.763 · 0.925 |
| Logistic regression | 0.674 | 0.764 · 0.929 |
| Nearest neighbours | 0.621 | 0.707 · 0.886 |

With ResNet-50 features the LDA (CV 0.500) and the network (0.492) are close.

## 3. What was tried and dropped

| Tried | Result | Code |
|---|---|---|
| Plain LDA (Exp 3 step 1) → camera-aware (step 2) | DINOv2-L OOD 0.732 · 0.902 → 0.734 · 0.916; kept, the camera term is the method | `frozen.py --step 1/2` |
| Averaging four views: crop, mirror, 5% and 40% padding (step 3) | DINOv2-L OOD 0.741 · 0.919 (+0.7 per image over step 2), four times the feature cost; dropped | `frozen.py --step 3` |
| Fine-tuning (step 4) | ResNet-50 all layers 0.568 · 0.787 (3 seeds, +3.6 per image over step 2); DINOv2-L LoRA 0.740 · 0.919, no better than step 3 without training; dropped | `history/` |
| Full fine-tuning of DINOv2-L, LoRA on ResNet-50, leaving photos without a detection out of fitting | not better; never reported | `explore/` |
| Smaller backbones, higher resolution, whole photo | see section 2 | `../george_followup` |
| Other classifiers | see section 2 | `../george_followup/heads.py` |
| Rare-species adjustment (tau · log prior, species balance; chosen on validation) | DINOv2-L OOD 0.734 · 0.916 → 0.747 · 0.916 (rare species 0.657 → 0.701); ResNet-50 0.532 · 0.754 → 0.530 · 0.742; not in the final method | `../george_followup/long_tail.py` |

Exp 3 numbers are test OOD with **pre-protocol settings**: steps 1-3 chosen on held-out training
cameras with Shayan's folds (before the team's `camera_folds.csv`), step 4's epoch and LoRA
strength on the validation cameras. That is why step 2 (0.734 · 0.916, shrinkage 0.1, camera
weight 8) differs from the final configuration (0.741 · 0.913, shrinkage 0.01, camera weight 2):
same model, different setting.

| Exp 3, test (pre-protocol) | ResNet-50 OOD | ResNet-50 ID | DINOv2-L OOD | DINOv2-L ID |
|---|---|---|---|---|
| 1 crop + plain LDA | 0.531 · 0.739 | 0.630 · 0.792 | 0.732 · 0.902 | 0.775 · 0.925 |
| 2 camera-aware LDA | 0.532 · 0.754 | 0.627 · 0.797 | 0.734 · 0.916 | 0.761 · 0.931 |
| 3 + four views | 0.549 · 0.758 | 0.641 · 0.806 | 0.741 · 0.919 | 0.764 · 0.932 |
| 4 fine-tuned | 0.568 · 0.787 (3 seeds) | – | LoRA 0.740 · 0.919 | – |

## 4. Files

| File | What it is |
|---|---|
| `features.py` | **feature extraction**: a frozen backbone over every photo's crop, saved per backbone / view / size / detector |
| `frozen.py` | Exp 3 steps 1-3: the LDA on saved features, OOD and ID |
| `settings.py` | paths, the final setting, and every Exp 3 setting with where it was chosen |
| `data.py` | which photos, loading saved features, and the crops beyond the protocol's (other paddings, mirror, compact detector) |
| `backbones.py` | the backbones: the team's DINOv2 and ResNet-50 wrappers, plus MobileNetV3 |
| `run_all.sh` | every Exp 3 number in order, with the expected result |
| `history/` | step 4, fine-tuning (dropped): `finetune.py`, `score_finetuned.py`, `finetuning.py` (network, LoRA) |
| `explore/` | the original exploration scripts, before this clean-up, kept as the record of how the settings were found (`explore2.py`: camera-aware grid; `explore3.py`: views; `explore4.py`: no-detection photos; `explore_heads.py`; `failure_analysis.py`; `cache_features.py` made the DINOv2-L store features; `score_test.py`, `score_random_burst.py` scored the first frozen results) |

## 5. Running

On vinzant, from this folder, with the repo root on the path (or `uv run` from the repo root):

```bash
source /zfs/ai4good/groups/camera-traps/env.sh
export PYTHONPATH=$(git rev-parse --show-toplevel) IWILDCAM_DATA_ROOT=$G/camera-trap/data
PY=$G/users/george/.venv/bin/python
CUDA_VISIBLE_DEVICES="" $PY frozen.py --backbone dinov2l --step 2      # CPU, about a minute
$PY features.py --backbone dinov2s --size 224 --sample 64 --out /tmp/x # GPU
$PY -m history.score_finetuned --backbone dinov2l                      # GPU
```

`GEORGE_RESULTS=/some/folder` writes results there instead of over the saved ones in
`users/george/exp3_results` and `followup_results`.

## 6. Open issues

- **ResNet-50 fine-tuned, seed 0:** rescoring the saved weights gives validation 0.6329 per
  image, not the reported 0.6293. Weights and inputs are identical; 31 near-tie photos flip
  under bfloat16. `history/score_finetuned.py` therefore stops before test for ResNet-50. Not
  resolved.
- **Compact-detector rows of the compute study were scored with the wrong detector
  confidences** (fixed in the code on 2026-12-08, not re-scored). See
  [`../george_followup`](../george_followup).
- **GPU environment:** vinzant's GPU is now an RTX PRO 5000 Blackwell (sm_120); the PyTorch in
  `users/george/.venv` (2.6) has no kernels for it, so `features.py` and step 4 need a newer
  PyTorch there before they can run on the GPU again. Everything on saved features runs on CPU.
