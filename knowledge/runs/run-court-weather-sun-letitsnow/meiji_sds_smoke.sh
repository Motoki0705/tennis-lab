#!/usr/bin/env bash
# Pass one frozen input bundle and one effect to an exclusive meiji-ia job.
set -euo pipefail
work=$(realpath -e "$1")
inputs=$(realpath -e "$2")
manifest_sha=$3
effect=$4
[[ "$manifest_sha" =~ ^[a-f0-9]{64}$ ]]
case "$effect" in rain|fog) ;; *) exit 2 ;; esac
run_dir=$(realpath "$(dirname "${BASH_SOURCE[0]}")")
source_dir="$work/vendor/letitsnow/source"
python="$work/vendor/letitsnow/venv/bin/python"
export HF_HOME="$work/cache/huggingface" HF_HUB_CACHE="$work/cache/huggingface/hub"
export HF_HUB_OFFLINE=1 PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
test -s "$work/environment-ready.txt"
fork=$("$python" -c 'import json, sys; print(json.load(open(sys.argv[1]))["repositories"][0]["commit"])' "$run_dir/vendor.json")
[[ $(git -C "$source_dir" rev-parse HEAD) == "$fork" ]]
(
  cd "$inputs"
  printf '%s  transfer.sha256\n' "$manifest_sha" | sha256sum --check --status
  sha256sum --check --status transfer.sha256
)

arguments=(--fixed-weather --config "$inputs/$effect.json" --tracks "$inputs/mpm-$effect"
           --views "$inputs/sds-inputs/views.json" --embedding-cache "$inputs/$effect-t5.pth"
           --bg_path '' --seed 42 --clip-start 250 --stop-after 3 --checkpoint-interval 1
           --offload model --cfg-execution batch --vae-checkpoint --vae-slicing --host-activations)
if [[ ${W2_PREFLIGHT:-0} == 1 ]]; then
  exec env CUDA_VISIBLE_DEVICES='' "$python" -u "$source_dir/optimize.py" "${arguments[@]}" \
    --checkpoint "$inputs/.preflight-$effect.pth" --validate-only
fi

output=${TENNIS_MEIJI_IA_OUTPUT_DIR:?Use the exclusive meiji-ia job wrapper}
test -n "${TENNIS_MEIJI_IA_DRIVE_OUTPUTS:?Declare the Drive output for this attempt}"
mkdir -p "$output"
# Expose at most 39 GiB to the Torch allocator, leaving space under the 40 GiB target.
export W2_TORCH_LIMIT_BYTES=$((39 * 1024 * 1024 * 1024))
export CUDA_DISABLE_PTX_JIT=1
timeout --signal=TERM --kill-after=30s 3450s "$python" -u "$run_dir/torch_entry.py" \
  "$source_dir/optimize.py" "${arguments[@]}" --checkpoint "$output/$effect.pth" \
  | tee "$output/sds-updates.jsonl"
(
  cd "$output"
  sha256sum "$effect.pth" sds-updates.jsonl > result.sha256
)
rclone copy --checksum --no-traverse "$output" "$TENNIS_MEIJI_IA_DRIVE_OUTPUTS"
