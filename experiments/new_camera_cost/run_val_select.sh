#!/usr/bin/env bash
# Run 12: re-check of Run 11's lead (label the most uncertain burst first) on the validation
# cameras (val_select.py), DINOv2 ViT-L crop (primary), ResNet-50 crop and BioCLIP crop.
# Needs the approval of Claude and GPT-6 Astra recorded in APPROVALS.md before it is started.
# Start it inside tmux on vinzant:  tmux new -d -s shayan-val ./run_val_select.sh
set -uo pipefail
G=/zfs/ai4good/groups/camera-traps
source "$G/env.sh"
W=$G/users/shayan
R=$W/pilot_a/results
cd "$W/ai4good2026-cameratraps"
NAME=val_select_v1
if [ -e "$R/$NAME" ]; then echo "results/$NAME exists; not overwriting"; exit 9; fi
LOG=$W/pilot_a/logs/${NAME}_$(date +%F_%H%M%S).log
.venv/bin/python "$W/pilot_a/val_select.py" \
    --cache vitl_crop="$G/features/dinov2_vitl14_reg_448_crop" --cache resnet_crop="$G/features/resnet50_448_crop" \
    --cache bioclip_crop="$W/pilot_a/features/bioclip_crop_paul" \
    --primary vitl_crop --repo . --out "$R/$NAME" --threads 32 --device cuda --max-iter 2000 --max-minutes 45 2>&1 | tee "$LOG"
status=${PIPESTATUS[0]}
echo "EXIT=$status" | tee -a "$LOG"
exit "$status"
