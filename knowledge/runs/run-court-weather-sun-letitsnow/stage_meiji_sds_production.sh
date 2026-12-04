#!/usr/bin/env bash
# Run from the LSF CPU queue to verify the production bundle before GPU use.
set -euo pipefail
umask 077
runtime=$(realpath -e "$1")
work=$(realpath -e "$2")
name=$3
sidecar_sha=$4
transfer_sha=$5
[[ "$sidecar_sha" =~ ^[a-f0-9]{64}$ && "$transfer_sha" =~ ^[a-f0-9]{64}$ ]]
[[ "$name" == "w2-sds-production-${transfer_sha:0:12}" ]]
publish="$work/$name"
sidecar="$publish/$name.files.json"
printf '%s  %s\n' "$sidecar_sha" "$sidecar" | sha256sum --check --status
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export RCLONE_CONFIG="$HOME/.config/tennis-lab/rclone-drive.conf"

inputs="$publish/inputs"
if [[ ! -d "$inputs" ]]; then
  stage=$(mktemp -d "$publish/stage.XXXXXXXX")
  "$runtime/venv/bin/python" "$runtime/checkout/.agents/skills/tennis-drive/scripts/drive.py" \
    --rclone-bin "$runtime/opt/system/bin/rclone" --timeout-seconds 2500 download-tree \
    "data/court_detection/weather-sun-ablation-v1/$name" "$stage/drive" \
    --expected-manifest "$sidecar" --progress-file "$stage/download.json"
  unpack="$stage/unpack"
  mkdir "$unpack"
  tar -I zstd --extract --no-same-owner --no-same-permissions \
    --file "$stage/drive/production.tar.zst" --directory "$unpack"
  cache="$work/captures-2c91faaf5ae9cf094344775a031f082205af66f70bb9b9ac80d18eeff76ff021"
  t5="$work/pilot-741525e789529c08a328f7384ec90be233c45475"
  ln -s "$cache" "$unpack/sds-inputs"
  ln -s "$t5/rain-t5.pth" "$t5/fog-t5.pth" "$unpack/"
  (
    cd "$unpack"
    printf '%s  transfer.sha256\n' "$transfer_sha" | sha256sum --check --status
    sha256sum --check --status transfer.sha256
  )
  mv -T "$unpack" "$inputs"
fi

for effect in rain fog; do
  W2_PREFLIGHT=1 bash "$inputs/meiji_sds_smoke.sh" "$work" "$inputs" "$transfer_sha" "$effect" 3 491 \
    | tee "$publish/preflight-$effect.json.partial"
  mv "$publish/preflight-$effect.json.partial" "$publish/preflight-$effect.json"
done
