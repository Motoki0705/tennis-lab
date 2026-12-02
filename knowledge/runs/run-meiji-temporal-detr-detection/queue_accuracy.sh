#!/usr/bin/env bash
# Score one approved condition under its host memory limit.
set -euo pipefail
umask 077

if [[ $# -ne 5 && $# -ne 7 ]]; then
  printf 'Usage: %s <condition> <assets> <benchmarks> <output-dir> <git-head> [<graphs> <parity>]\n' "$0" >&2
  exit 2
fi
condition=$1
assets=$2
benchmarks=$3
output=$4
head=$5
model_options=()
case "$condition" in
  taq-pt16-stride1|taq-pt16-stride2|taq-pt16-qpn-minus1|memotr-pt16-stride1|memotr-pt16-stride2|memotr-pt16-memory-0|memotr-pt16-memory-0.04)
    [[ $# -eq 5 ]] || exit 2
    : "${TENNIS_LAB_DINO_EXTENSION:?Set the pinned CUDA extension path}"
    [[ "$TENNIS_LAB_DINO_EXTENSION" = /* ]] || exit 2
    ;;
  memotr-trt16-stride1)
    [[ $# -eq 7 && "$6" = /* && "$7" = /* ]] || exit 2
    model_options=(--graphs "$6" --parity "$7")
    ;;
  *) printf 'Unknown approved accuracy condition: %s\n' "$condition" >&2; exit 2 ;;
esac
: "${TENNIS_RUN_ID:?Run this payload via the shared training queue}"
: "${TENNIS_REPRO_DIR:?Run this payload via the shared training queue}"
if [[ "${TENNIS_GPU_RESOURCE:-}" != half ]]; then
  printf 'Use a half queue reservation for the accuracy job.\n' >&2
  exit 2
fi
for path in "$assets" "$benchmarks" "$output"; do
  [[ "$path" = /* ]] || { printf 'Expected an absolute path: %s\n' "$path" >&2; exit 2; }
done

repo=$(git rev-parse --show-toplevel)
if [[ "$PWD" != "$repo" || "$(git rev-parse HEAD)" != "$head" ||
      -n "$(git status --porcelain --untracked-files=no)" ]]; then
  printf 'Use the specified clean worktree at %s.\n' "$head" >&2
  exit 2
fi
run="$repo/knowledge/runs/run-meiji-temporal-detr-detection"
mkdir -p -- "$(dirname -- "$output")"
mkdir -- "$output"
printf '%s\n' "$output" > "$TENNIS_REPRO_DIR/output_dir.txt"
export PYTHONPATH="$repo:$run" OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=4 MKL_NUM_THREADS=2 HF_HUB_OFFLINE=1

# A scope preserves the private process group owned by the training queue.
exec systemd-run --user --quiet --scope --property=MemoryMax=6G -- \
  /usr/bin/time --output="$output/host-usage.txt" \
  --format='peak_rss_kib=%M\nwall_seconds=%e\nexit_code=%x' \
  "$assets/temporal-adapter-venv/bin/python" -B -u "$run/run_sequence.py" \
  --cohort "$benchmarks/multiview-player-evaluation-v1" --output "$output" \
  accuracy --condition "$condition" --source "$benchmarks/multiview-v1" --assets "$assets" "${model_options[@]}"
