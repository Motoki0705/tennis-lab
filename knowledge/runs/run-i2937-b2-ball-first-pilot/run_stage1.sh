#!/usr/bin/env bash
# B2 stage 1 over a global range of Meiji video_000: chunks, ball nodes,
# fixed-camera triangulation, ball windows and the window clips for stage 2.
# Run from the repository root through the training queue (TENNIS_RUN_ID).
set -euo pipefail

out=${1:?usage: run_stage1.sh OUTPUT START END CHECKPOINT_ROOT ALIGNMENT}
start=${2:?}
end=${3:?}
checkpoints=${4:?}
alignment=${5:?}
bundle=knowledge/runs/run-i2937-b2-ball-first-pilot
raw=$(readlink -f data/tennis_multiview/raw/meiji_4cam/video_000)
sync=$(readlink -f data/tennis_multiview/processed/meiji_4cam/dataset)
export PYTHONPATH="$PWD"
mkdir -p "$out"
git rev-parse HEAD >"$out/git-head.txt"

step() {
    local name=$1
    shift
    echo "[stage1] $(date -Is) start $name"
    /usr/bin/time -v -o "$out/time-$name.txt" "$@"
    echo "[stage1] $(date -Is) done $name"
}

step export .venv/bin/python -B "$bundle/export_chunks.py" --raw "$raw" --sync-dataset "$sync" \
    --output "$out/dataset" --start "$start" --end "$end" --chunk-seconds 60 --workers 6 \
    --report "$out/export.json"
step ball .venv/bin/python -B "$bundle/ball_stage.py" --dataset "$out/dataset" \
    --checkpoint-root "$checkpoints" --output "$out/ball"
step windows .venv/bin/python -B "$bundle/ball_windows.py" --dataset "$out/dataset" --ball "$out/ball" \
    --alignment "$alignment" --config "$bundle/window-config.json" \
    --reference "$bundle/reference.json" --report "$out/windows.json" --track "$out/track.npz"
step window-export .venv/bin/python -B "$bundle/export_chunks.py" --raw "$raw" --sync-dataset "$sync" \
    --output "$out/windows-dataset" --windows "$out/windows.json" --workers 6 \
    --report "$out/window-export.json"
du -sb "$out/dataset" "$out/ball" "$out/windows-dataset" >"$out/storage.txt"
date -Is >"$out/COMPLETE"
