#!/usr/bin/env bash
# Replay the qualification plan, then build and compare an instrumented plan.
set -euo pipefail
umask 077

if [[ $# -ne 6 ]]; then
    printf 'Usage: %s <model> <assets> <primary-worktree> <source-benchmark> <output-root> <git-head>\n' "$0" >&2
    exit 2
fi
model=$1
assets=$2
primary=$3
source=$4
out=$5/$model
head=$6
case "$model" in
    taq-motr-mix) frames=(250 282) ;;
    memotr) frames=(250 282 308) ;;
    *) printf 'Unknown model %s\n' "$model" >&2; exit 2 ;;
esac
: "${TENNIS_RUN_ID:?Run through the shared queue}"
: "${TENNIS_REPRO_DIR:?Run through the shared queue}"
: "${TENNIS_LAB_DINO_EXTENSION:?Set the verified CUDA extension path}"
[[ "${TENNIS_GPU_RESOURCE:-}" == all ]] || { printf 'Reserve the whole GPU for the diagnostic build.\n' >&2; exit 2; }
for path in "$assets" "$primary" "$source" "$out" "$TENNIS_LAB_DINO_EXTENSION"; do
    [[ "$path" = /* ]] || { printf 'Expected an absolute path: %s\n' "$path" >&2; exit 2; }
done
repo=$(git rev-parse --show-toplevel)
if [[ "$PWD" != "$repo" || "$(git rev-parse HEAD)" != "$head" ||
      -n "$(git status --porcelain --untracked-files=no)" ]]; then
    printf 'Use the clean diagnosis worktree at %s.\n' "$head" >&2
    exit 2
fi
run="$repo/knowledge/runs/run-meiji-temporal-detr-detection"
index="$run/gpu-qualification-results.json"
qualification=$(jq -er --arg model "$model" '.cases[$model].trt16.output_dir_relative_to_worktree' "$index")
plans=$(jq -ec --arg model "$model" '.cases[$model].trt16.build.graphs | map_values(.plan_sha256)' "$index")
graphs="$primary/$qualification/plugin-fp16"
media="$source/videos/video_000/clips/clip_004/media/cam3.mp4"
mkdir -p -- "$(dirname -- "$out")"
mkdir -- "$out"
printf '%s\n' "$out" > "$TENNIS_REPRO_DIR/output_dir.txt"
export PYTHONPATH="$repo:$run" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1
common=(--model "$model" --assets "$assets" --graphs "$graphs" --media "$media"
    --out "$out" --plan-sha256 "$plans" --sample-frames "${frames[@]}")
for stage in replay build trt torch; do
    "$assets/temporal-adapter-venv/bin/python" -B -u "$run/diagnose_temporal_trt.py" "$stage" "${common[@]}"
done
