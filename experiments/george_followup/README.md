# George's follow-ups: which backbone, which classifier, and the TA's questions

Everything here works on the frozen features of [`../george_exp3`](../george_exp3) (start
there for the final method and a summary of results). Sections 1 and 2 are the evidence for
the final choice (DINOv2-L + camera-aware LDA); sections 3-5 answer the TA's other questions.
Each study also ran with ResNet-50 as the baseline; no backbone was trained on iWildCam
(MegaDetector, used for the crops by the whole team, was probably trained on photos that
include WCS's, iWildCam's source).

Macro F1 as **per image · per burst**. Results go to
`/zfs/ai4good/groups/camera-traps/users/george/followup_results/` (or `$GEORGE_RESULTS/followup_results`).

## 1. Which backbone, input size, crop or whole photo — `efficiency_accuracy.py`

Every combination in `combinations.py` (5 backbones × 112-448 px × crop / whole photo × two
detectors) gets the camera-aware LDA with its own shrinkage and camera weight, chosen on
held-out training cameras; then validation, test OOD and test ID, and accuracy by animal size.
The row `dinov2l 448px crop` is the final configuration's test score. `--only NAME...` re-runs
single rows into `efficiency_accuracy_only.json`.

The held-out camera groups are this script's own 5 random groups (made before the team fixed
`data/camera_folds.csv`), kept because the test cameras were scored with the settings they
chose; for DINOv2-L 448 px they give the same setting as the team protocol (0.01, 2).

## 2. Which classifier — `heads.py`

Four classifiers on the same frozen crop features: camera-aware LDA, logistic regression, a
one-hidden-layer network (3 seeds), nearest neighbours. Each one's setting is chosen by
per-image macro F1 on the team's 5 camera-wise folds (`iwildcam.folds`), then scored on the
validation cameras. The test cameras are not read. DINOv2-L: LDA 0.707 on CV, the network
0.686, logistic regression 0.674, nearest neighbours 0.621. ResNet-50: LDA 0.500, network 0.492.

## 3. Compute cost — `efficiency_cost.py`, `detector_cost.py`, `efficiency_report.py`

Parameters, GFLOPs and single-photo latency on 4 threads of vinzant's CPU (an AMD EPYC 7763
server CPU; power not measured; only ratios between models are meaningful, a Raspberry Pi
would be slower). Whole pipeline per photo: DINOv2-L 448 + MegaDetector v5a 4.3 s;
DINOv2-S 224 + MegaDetector v6-compact 0.13 s. `efficiency_report.py` puts cost against
accuracy and marks the trade-off frontier on validation.

**Error, found 2026-12-08:** for the three compact-detector rows (`... md6c`) the burst vote,
the choice of setting and the animal-size groups used MegaDetector **v5a**'s confidences and
boxes instead of the compact detector's, because `detector_confidence` was called without the
detector. Their per-image test scores come from compact-detector crops, but the per-burst
scores (e.g. DINOv2-S 224 + v6-compact, OOD 0.637 · 0.864) are not what that pipeline would
get on its own, and the chosen setting may differ. The code is fixed; those rows have not
been re-scored.

| Script | What it does | Where it runs |
|---|---|---|
| `efficiency_cost.py` | backbone parameters, GFLOPs, CPU latency at each input size | CPU |
| `detector_cost.py` | the same for MegaDetector v5a and v6-compact at 1280 px | CPU, `.venv-megadetector` |
| `detect.py` | MegaDetector v6-compact over every labelled photo | GPU, `.venv-megadetector` |
| `run_features.py` | features of every combination (runs `../george_exp3/features.py`) | GPU |
| `efficiency_report.py` | pipeline cost against accuracy, frontier on validation, figures | CPU |

## 4. Calibration — `calibration.py`

Can the classifier's score be read as a confidence? A softmax temperature is fitted on the
validation cameras, separately for photos and bursts. DINOv2-L, test OOD: expected calibration
error per image 0.153 → 0.056; per burst already 0.025 before. Leaving out the least confident
10% of photos raises per-image macro F1 from 0.734 to 0.785.

## 5. Rare species — `long_tail.py`

Species split into thirds by training bursts. Prior adjustment (tau × log share of training
bursts) and species balance in the within-species covariance, chosen on validation, then
scored once on test next to the plain classifier. DINOv2-L, OOD: 0.734 · 0.916 → 0.747 · 0.916
(rare thirds 0.657 → 0.701). ResNet-50: 0.532 · 0.754 → 0.530 · 0.742. Not in the final method.

## Running

```bash
bash run_cpu.sh                                                       # everything on saved features (CPU)
bash ../../scripts/when_gpu_free.sh bash run_gpu.sh                   # compact detector + features (GPU)
GEORGE_RESULTS=/tmp/check python heads.py --backbone dinov2l --heads lda   # one check, written elsewhere
```

Scripts import Experiment 3's modules and the team's `iwildcam` package through `exp3_path.py`.
Helpers: `common.py` (the OOD and ID settings), `combinations.py` (what the efficiency study
covers), `plots.py` (figures).

Calibration and long tail run on Exp 3's step-2 setting (shrinkage 0.1, camera weight 8 for
DINOv2-L), not the final one.
