# Data and evaluation protocol

Why this exists: by November each of us had a working pipeline, but no two of them scored
the same way (different validation sets, metrics, heads, seeds, and different rules for
touching test), so our numbers could not be put in one table. This protocol fixes the data
handling and the evaluation once; methods plug into it. Every fixed value lives in
`iwildcam/protocol.py`; changing one is a protocol change and gets a line in the changelog
at the bottom.

## 1. Task and split

- iWildCam 2020, the 60 species of `iwildcam.data.load_task()` (junk categories removed).
- Split `official_ood`: 216 training cameras, 32 validation cameras, 46 test cameras. No
  camera appears in two parts.
- Images are read from the full-resolution originals (the Kaggle archive's `train/` folder).

## 2. Input: the animal crop

The crop is the most confident MegaDetector **v5a** animal box with confidence ≥ 0.2, made square in pixels,
15% padding per side, shifted to stay inside the frame, cut from the original. Below 0.2 or
no box: the whole frame. (`iwildcam/crops.py`; boxes: Pia's v5a run, `data/md-v5a.json.gz`.)

Top-k pooling: every photo, training photos included, is described by the
detector-confidence-weighted mean of the features of its top k qualifying animal crops
(`TOP_K_CROPS = 3` in `iwildcam/protocol.py`; `iwildcam/multibox.py`). The head is fit on these
pooled features and predicts from them. With a linear LDA head, scoring the weighted mean of
the features gives the weighted mean of the per-crop scores. One frame still contributes one
species prediction to the burst vote. Zero or one qualifying box: the frame's single feature.
The extra crops are embedded on first use (originals and, in practice, a GPU needed) and cached
next to the feature store. Configurations frozen without `crop_prediction` (e.g.
`dinov2l_lda_cam.json`) use the best crop only.

Why: cropping is the single largest gain we measured that is not a backbone change. Pia,
ResNet-50 end to end: whole frame 0.418 → crop 0.503 (test, 3 seeds). Shayan: the cost of an
unseen camera drops from 11.7 to 5.3 points for DINOv2-L with crops. Tighter SAM masks were
not better than the box crop (Pia).

## 3. Backbones and the feature store

Backbones are frozen. Each is an entry in `iwildcam/backbones.py`; images are squashed to the
backbone's input size.

| name | model | input | dim |
|---|---|---|---|
| `dinov2l` | DINOv2 ViT-L/14 with registers | 448 | 2048 |

Features are computed once (`scripts/extract_features.py`) into the feature store
(`features/`, or `$IWILDCAM_FEATURES`), up to three folders per backbone:

| folder | contents | who may read it |
|---|---|---|
| `<name>` | train + val cameras, labelled and empty frames | anyone, any time |
| `<name>_testempty` | empty frames of the test cameras | anyone: unsupervised adaptation, allowed by the task |
| `<name>_test` | labelled test images | only through `iwildcam.ledger` (section 6) |

Each folder records how it was made (`config.json`: weights, size, crop rule, hash of the
detections file, row counts) and is complete only once `manifest.json` exists. Read with
`iwildcam.store.load()`. Do not write into another person's folder; make a new one.

Adding a backbone: one `Spec` in `backbones.py`, then run the extraction for the three folders.

## 4. Choosing settings

Every setting (classifier regularisation, augmentation weight, threshold, epoch...) is chosen
by the **mean over the 5 camera-wise cross-validation folds of the training cameras**:
fit on 4 folds' cameras, score the held-out fold's cameras.

- Folds are fixed in `data/camera_folds.csv` (committed): cameras sorted by region, random
  within region, dealt round-robin (Shayan's scheme). Use `iwildcam.folds.fold_of()`.
- The 32 official validation cameras are reported after the choice, as a check, with a
  camera-bootstrap 95% interval. They are not used to choose. Reason: with 32 cameras the
  interval on per-burst F1 is about ±5 points (DINOv2-L: 0.87–0.97), wider than most
  differences we care about; DINOv2 vs DINOv3 and several of our ablations were inside it.
- Selection metric: mean per-image macro F1 over the folds (per burst is near its ceiling and
  moves in coarse steps; the burst vote is applied on top of the chosen setting anyway).
- Anything stochastic (training, augmentation sampling): at least 3 seeds, report mean ± std.

## 5. Scoring

- **Macro F1** over the species present in the evaluated set (`iwildcam.metrics.macro_f1`).
- Always report two numbers, **per image · per burst**. Per burst uses the
  **detector-weighted burst vote** (Paul): each photo votes for its prediction with weight =
  MegaDetector's animal confidence; the burst's winner is given to all its photos. On
  ResNet-50 this is worth about +10 points over per image; an unweighted vote about +3.
- Intervals: `iwildcam.metrics.camera_bootstrap` resamples whole cameras (images of one
  camera are not independent). For a comparison, bootstrap the difference, not each side.
- Classifier default: the camera-aware linear discriminant (George, `iwildcam/lda.py`),
  fitted on the training cameras only, each burst counting once. A method that needs another
  head reports the LDA result next to its own.

## 6. Test access

- The test cameras are scored **once per final configuration**. A final configuration is a
  JSON file in `configs/final/` produced after section 4; it pins the backbone, the head and
  every chosen value.
- Test features are read only through `iwildcam.ledger.load_test()`, which appends who/when/
  commit to `results/test_ledger.jsonl` and refuses a configuration already scored. The ledger
  is committed. `iwildcam.pipeline --test` also checks that official val reproduces the number
  in the config before opening test.
- Ablations, sweeps and "which is better" questions are answered on CV + official val, never
  on test.
- Results that used test before this protocol (Pia's per-mode test numbers, the
  ensemble one-off, George's exp3) stay valid as reported, but are marked "pre-protocol" and
  are not reused to pick anything.

## 7. Using test-camera empty frames

Allowed (no labels involved). Report such methods as **target adaptation**, separately from
source-only methods, and also run the same method with training-camera empty frames
(source backgrounds), so we see whether the target frames themselves help. (Pia's and Junwu's
designs already do this.) Validation analogue: for CV, the held-out fold's empty frames play
the role of the target frames.

## 8. What this branch contains

This is the submission version: only the final method and what it needs. The team's other
experiments (background replacement, copy-paste augmentation, fine-tuning, BioCLIP 2, DINOv3,
long-tail and calibration follow-ups, the cost of a new camera) are on the branch
`consolidated`, under `experiments/<person_topic>/`, each with its own README.

## Changelog
- 2026-11-22: single entry point `iwildcam/pipeline.py` with YAML configs; section 8 lists what is
  consolidated and what stays a separate experiment.
- 2026-11-22: first version (Paul). Selection by per-image CV macro F1 (decided over per burst,
  which for DINOv2-L would pick shrinkage 0.3 / camera weight 16 instead of 0.01 / 2).

- 2026-12-06: Standard crop inference pools the three highest-confidence qualifying animal boxes.
- 2026-12-15: The pipeline fits the head on the pooled features too, as the scored test run (`dinov2l_lda_cam_top3`, 10 Dec) did.
