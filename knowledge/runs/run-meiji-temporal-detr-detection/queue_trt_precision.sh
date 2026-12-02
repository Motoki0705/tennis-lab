#!/usr/bin/env bash
# Build one precision-only candidate and run the qualification crossing gate.
set -euo pipefail
umask 077

if [[ $# -lt 6 || "$1" != 1 && "$1" != 2 ]]; then
    printf 'Usage: %s <1|2> <model> <assets> <source-benchmark> <output-root> <git-head> [fp32-region ...]\n' "$0" >&2
    exit 2
fi
trial=$1
model=$2
assets=$3
source=$4
out=$5/attempt-$trial/$model
head=$6
shift 6
case "$model" in
    taq-motr-mix|memotr) ;;
    *) printf 'Unknown model %s\n' "$model" >&2; exit 2 ;;
esac
[[ $# -gt 0 ]] || { printf 'Provide the diagnosed ONNX regions for this trial.\n' >&2; exit 2; }
: "${TENNIS_RUN_ID:?Run through the shared queue}"
: "${TENNIS_REPRO_DIR:?Run through the shared queue}"
: "${TENNIS_LAB_DINO_EXTENSION:?Set the verified CUDA extension path}"
[[ "${TENNIS_GPU_RESOURCE:-}" == all ]] || { printf 'Reserve the whole GPU for this build.\n' >&2; exit 2; }
for path in "$assets" "$source" "$out" "$TENNIS_LAB_DINO_EXTENSION"; do
    [[ "$path" = /* ]] || { printf 'Expected an absolute path: %s\n' "$path" >&2; exit 2; }
done
repo=$(git rev-parse --show-toplevel)
if [[ "$PWD" != "$repo" || "$(git rev-parse HEAD)" != "$head" ||
      -n "$(git status --porcelain --untracked-files=no)" ]]; then
    printf 'Use the clean trial worktree at %s.\n' "$head" >&2
    exit 2
fi
mkdir -p -- "$(dirname -- "$out")"
mkdir -- "$out"
printf '%s\n' "$out" > "$TENNIS_REPRO_DIR/output_dir.txt"
printf '%s\n' "$@" > "$out/fp32-regions.txt"
run="$repo/knowledge/runs/run-meiji-temporal-detr-detection"
py="$assets/temporal-adapter-venv/bin/python"
export PYTHONPATH="$repo:$run" OMP_NUM_THREADS=4 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1
precision=()
for region in "$@"; do
    precision+=(--fp32-region "$region")
done
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 "$py" -B -u "$run/export_temporal_onnx.py" \
    --assets "$assets" --out "$out/export" --model "$model" --variant plugin-fp16 "${precision[@]}"
graphs="$out/export/$model/plugin-fp16"
verify=("$py" -B -u "$run/verify_temporal_onnx.py")
"${verify[@]}" build --model "$model" --graphs "$graphs" --workspace-mib 1024 --receipt "$out/build.json"
common=(--assets "$assets" --model "$model" --clip video_000/clip_004 --camera cam3
    --media "$source/videos/video_000/clips/clip_004/media/cam3.mp4"
    --media-sha256 2c0ca07ec45c641a055aabaffbb0753dfc4e82559443d19c3486269d8c9b25c6
    --start 250 --count 61)
"${verify[@]}" capture "${common[@]}" --backend pt16 --out "$out/pt16.npz"
if ! "${verify[@]}" capture "${common[@]}" --backend trt16 --graphs "$graphs" --out "$out/trt16.npz" --repeat; then
    if [[ -f "$out/trt16.failure.json" ]] && jq -e \
        '.error.message | contains("Decoder produced a nonfinite logit for a valid query")' \
        "$out/trt16.failure.json" >/dev/null; then
        # Count and classify invalid logits on the same failed plan.
        plans=$(jq -ec '.graphs | map_values(.plan_sha256)' "$out/build.json")
        "$py" -B -u "$run/diagnose_temporal_trt.py" replay \
            --model "$model" --assets "$assets" --graphs "$graphs" \
            --media "$source/videos/video_000/clip_004/media/cam3.mp4" \
            --out "$out" --plan-sha256 "$plans" --sample-frames 250
    fi
    test -s "$out/trt16.npz" && test -s "$out/trt16.json" || exit 1
fi
"${verify[@]}" compare --reference "$out/pt16.npz" --candidate "$out/trt16.npz" --receipt "$out/parity.json"
