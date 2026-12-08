#!/usr/bin/env bash
# CPU part of the follow-ups, on vinzant: re-check Experiment 3, then calibration, long tail,
# the classifier comparison and the backbone / resolution study.
#   bash experiments/george_followup/run_cpu.sh
# Set GEORGE_RESULTS=/some/folder to write the results there instead of over the saved ones.
set -euo pipefail
G=/zfs/ai4good/groups/camera-traps
source $G/env.sh
HERE=$(cd "$(dirname "$0")" && pwd)
export IWILDCAM_DATA_ROOT=$G/camera-trap/data CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=16 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$(cd "$HERE/../.." && pwd)${PYTHONPATH:+:$PYTHONPATH}"
PY=${PY:-$G/users/george/.venv/bin/python}
LOG=$G/users/george/logs/followup_cpu.log
{
cd "$HERE/../george_exp3"
for b in resnet50 dinov2l; do for s in 1 2 3; do $PY frozen.py --backbone $b --step $s; done; done
cd "$HERE"
for b in resnet50 dinov2l; do $PY calibration.py --backbone $b; done
for b in resnet50 dinov2l; do $PY long_tail.py --backbone $b; done
for b in resnet50 dinov2l; do $PY heads.py --backbone $b; done
$PY efficiency_accuracy.py
$PY efficiency_report.py
echo "cpu part done"
} 2>&1 | tee -a $LOG
