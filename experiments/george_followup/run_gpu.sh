#!/usr/bin/env bash
# GPU part of the compute-cost study, on vinzant: the compact MegaDetector over every labelled
# photo, then the features of every combination. Start it through the team's waiting script
# so it only begins once the shared GPU is free:
#   tmux new -d -s george-followup-gpu \
#       bash scripts/when_gpu_free.sh bash experiments/george_followup/run_gpu.sh
set -o pipefail
G=/zfs/ai4good/groups/camera-traps
source $G/env.sh
HERE=$(cd "$(dirname "$0")" && pwd)
export IWILDCAM_DATA_ROOT=$G/camera-trap/data PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$(cd "$HERE/../.." && pwd)${PYTHONPATH:+:$PYTHONPATH}"   # the team's iwildcam package
cd "$HERE"
LOG=$G/users/george/logs/followup_gpu.log
if [ ! -f $G/users/george/detections/md6c.json ]; then
    $G/users/george/.venv-megadetector/bin/python -W ignore detect.py 2>&1 | grep --line-buffered -E "^[0-9,]+ /|wrote|Error" | tee -a $LOG
    [ "${PIPESTATUS[0]}" -ne 0 ] && exit 1
fi
$G/users/george/.venv/bin/python run_features.py --all 2>&1 | grep --line-buffered -vE "xFormers|warnings.warn" | tee -a $LOG
exit "${PIPESTATUS[0]}"
