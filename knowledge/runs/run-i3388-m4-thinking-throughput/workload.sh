#!/usr/bin/env bash
set -euo pipefail
umask 077
root="$TENNIS_MEIJI_IA_ROOT"
src="$root/preparation/m4-profile-47702d3ea4e6"
out="$TENNIS_MEIJI_IA_OUTPUT_DIR/M4-thinking-profile"
head=47702d3ea4e618e195abc7dd2b4bbe1ffaf9b1f9
test "$(git rev-parse HEAD)" = "$head"
(cd "$src" && sha256sum -c --quiet workload.sha256)
mkdir -m 700 "$out"
cp "$src/workload.sha256" "$out/source-SHA256SUMS"
export PYTHONPATH="$src:$PWD${PYTHONPATH:+:$PYTHONPATH}"
export HF_HOME="$root/cache/hf-home" HF_HUB_CACHE="$root/cache/hf" HF_HUB_OFFLINE=1
export HF_MODULES_CACHE="$root/cache/vllm-modules"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_USE_FLASHINFER_SAMPLER=0
export FLASHINFER_WORKSPACE_BASE="$root/cache/vllm"
python="$root/vllm-venv/bin/python"
printf 'profile_head=%s lsf_job=%s gpu_wall_limit_minutes=75\n' "$head" "$LSB_JOBID"
status=0
timeout --kill-after=14s 4220s "$python" -u "$src/profile_m4.py" driver "$out" "$root" || status=$?
"$python" "$src/summarize_profile.py" "$out" || status=$?
(
  cd "$out"
  find . -maxdepth 1 -type f -name '*.json*' -print0 | sort -z | xargs -0 -r sha256sum > SHA256SUMS
)
rclone copy --checksum --no-traverse "$TENNIS_MEIJI_IA_OUTPUT_DIR" "$TENNIS_MEIJI_IA_DRIVE_OUTPUTS" || status=$?
exit "$status"
