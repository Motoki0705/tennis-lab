#!/usr/bin/env bash
# Queue payload for one model and one qualification stage.
set -euo pipefail
umask 077

if [[ $# -ne 7 ]]; then
  printf 'Usage: %s <pt16|trt16> <model> <assets> <benchmarks> <output-root> <git-head> <workspace-MiB>\n' "$0" >&2
  exit 2
fi
stage=$1
model=$2
assets=$3
benchmarks=$4
out=$5/$model
head=$6
workspace=$7
case "$model" in
  taq-motr-mix|memotr) ;;
  *) printf 'Unknown model %s\n' "$model" >&2; exit 2 ;;
esac
case "$stage:${TENNIS_GPU_RESOURCE:-}" in
  pt16:half|trt16:all) ;;
  *) printf 'PT16 requires a half queue job and TRT16 requires an all queue job.\n' >&2; exit 2 ;;
esac
: "${TENNIS_RUN_ID:?Run this payload via the shared queue}"
: "${TENNIS_REPRO_DIR:?Run this payload via the shared queue}"
: "${TENNIS_LAB_DINO_EXTENSION:?Set the pinned CUDA extension path}"
for path in "$assets" "$benchmarks" "$out" "$TENNIS_LAB_DINO_EXTENSION"; do
  [[ "$path" = /* ]] || { printf 'Expected an absolute path: %s\n' "$path" >&2; exit 2; }
done
repo=$(git rev-parse --show-toplevel)
if [[ "$PWD" != "$repo" || "$(git rev-parse HEAD)" != "$head" ||
      -n "$(git status --porcelain --untracked-files=no)" ]]; then
  printf 'Use the specified clean worktree at %s.\n' "$head" >&2
  exit 2
fi
run="$repo/knowledge/runs/run-meiji-temporal-detr-detection"
source="$benchmarks/multiview-v1"
cohort="$benchmarks/multiview-player-evaluation-v1"
python="$assets/temporal-adapter-venv/bin/python"
export PYTHONPATH="$repo:$run" OMP_NUM_THREADS=4 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1
verify=("$python" -B -u "$run/verify_temporal_onnx.py")

if [[ "$stage" == pt16 ]]; then
  mkdir -p -- "$out"
  printf '%s\n' "$out/pt16" > "$TENNIS_REPRO_DIR/output_dir.txt"
  "$python" -B -u "$run/smoke_pt16.py" --model "$model" --assets "$assets" \
    --source "$source" --cohort "$cohort" --output "$out/pt16"
  common=(--assets "$assets" --model "$model" --clip video_000/clip_003 --camera cam0
    --media "$source/videos/video_000/clips/clip_003/media/cam0.mp4"
    --media-sha256 a91275dfed5bcc79a9bc32fce558c7b349210dce2f45d0bd97a6af95ba666d82
    --start 0 --count 12)
  for backend in pt32-cuda pt16; do
    "${verify[@]}" capture "${common[@]}" --backend "$backend" --out "$out/pt16/$backend.npz"
  done
  "${verify[@]}" compare --reference "$out/pt16/pt32-cuda.npz" --candidate "$out/pt16/pt16.npz" \
    --receipt "$out/pt16/precision.json"
else
  dest="$out/trt16"
  mkdir -p -- "$out"
  mkdir -- "$dest"
  printf '%s\n' "$dest" > "$TENNIS_REPRO_DIR/output_dir.txt"
  if ! jq -e --arg head "$head" --arg model "$model" \
    '.environment.execution_head == $head and .model == $model and .input_frames == 369 and .nonfinite_output_observed == false' \
    "$out/pt16/summary.json" > /dev/null || ! test -s "$out/pt16/precision.json"; then
    printf 'Complete the matching PT16 qualification first.\n' >&2
    exit 1
  fi
  graphs="$dest/plugin-fp16"
  cp -aL -- "$assets/onnx-ready/$model/plugin-fp16" "$graphs"
  "${verify[@]}" build --model "$model" --graphs "$graphs" --workspace-mib "$workspace" \
    --receipt "$dest/build.json"
  common=(--assets "$assets" --model "$model" --clip video_000/clip_004 --camera cam3
    --media "$source/videos/video_000/clips/clip_004/media/cam3.mp4"
    --media-sha256 2c0ca07ec45c641a055aabaffbb0753dfc4e82559443d19c3486269d8c9b25c6
    --start 250 --count 61)
  "${verify[@]}" capture "${common[@]}" --backend pt16 --out "$dest/pt16.npz"
  if ! "${verify[@]}" capture "${common[@]}" --backend trt16 --out "$dest/trt16.npz" \
    --graphs "$graphs" --repeat; then
    # Reset mismatch still leaves a complete trace for the parity failure report.
    test -s "$dest/trt16.npz" && test -s "$dest/trt16.json" || exit 1
  fi
  "${verify[@]}" compare --reference "$dest/pt16.npz" --candidate "$dest/trt16.npz" \
    --receipt "$dest/parity.json"
fi
