#!/usr/bin/env bash
# Experiment 3 (pre-protocol): every number of steps 1-4, in order, with the expected result.
# Run on vinzant from any folder:
#   source /zfs/ai4good/groups/camera-traps/env.sh && bash experiments/george_exp3/run_all.sh
# Set GEORGE_RESULTS=/some/folder to write the results there instead of over the saved ones.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
export PYTHONPATH="$(cd "$HERE/../.." && pwd)${PYTHONPATH:+:$PYTHONPATH}"   # the team's iwildcam package
PY=${PY:-/zfs/ai4good/groups/camera-traps/users/george/.venv/bin/python}
cd "$HERE"

# 1. Features (GPU, once; the folders already exist, so these stop right away)
for backbone in resnet50 dinov2l; do
    for view in crop flip pad05 pad40; do
        $PY features.py --backbone $backbone --view $view        || true
        $PY features.py --backbone $backbone --view $view --test || true
    done
done

# 2. Steps 1-3: frozen backbone (CPU, seconds)       expected  OOD image · burst   ID image · burst
CUDA_VISIBLE_DEVICES="" $PY frozen.py --backbone resnet50 --step 1   # 0.531 · 0.739   0.630 · 0.792
CUDA_VISIBLE_DEVICES="" $PY frozen.py --backbone dinov2l  --step 1   # 0.732 · 0.902   0.775 · 0.925
CUDA_VISIBLE_DEVICES="" $PY frozen.py --backbone resnet50 --step 2   # 0.532 · 0.754   0.627 · 0.797
CUDA_VISIBLE_DEVICES="" $PY frozen.py --backbone dinov2l  --step 2   # 0.734 · 0.916   0.761 · 0.931
CUDA_VISIBLE_DEVICES="" $PY frozen.py --backbone resnet50 --step 3   # 0.549 · 0.758   0.641 · 0.806
CUDA_VISIBLE_DEVICES="" $PY frozen.py --backbone dinov2l  --step 3   # 0.741 · 0.919   0.764 · 0.932

# 3. Step 4: fine-tuning (GPU, hours). The saved weights exist, so training stops right away;
#    delete or move them to train again.
for seed in 0 1 2; do $PY -m history.finetune --backbone resnet50 --seed $seed || true; done
$PY -m history.finetune --backbone dinov2l --seed 0 || true

# Known open issue: ResNet-50 seed 0 validation is now 0.6329, not 0.6293 (settings.py), so
# this stops before test for ResNet-50.
$PY -m history.score_finetuned --backbone resnet50 || true   # 0.568 ± 0.003 · 0.787 ± 0.002
$PY -m history.score_finetuned --backbone dinov2l            # 0.740 · 0.919
