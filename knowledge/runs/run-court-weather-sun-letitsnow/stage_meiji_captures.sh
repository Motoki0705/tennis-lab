#!/usr/bin/env bash
# Download the immutable capture archive and verify its inner file pins on CPU.
set -euo pipefail
umask 077
runtime=$(realpath -e "$1")
work=$(realpath -e "$2")
remote=$3
sidecar=$(realpath -e "$4")
sidecar_sha=$5
receipt_sha=$6
proxy_sha=$7
run_dir=$(realpath "$(dirname "${BASH_SOURCE[0]}")")
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1
export RCLONE_CONFIG="$HOME/.config/tennis-lab/rclone-drive.conf"
for digest in "$sidecar_sha" "$receipt_sha" "$proxy_sha"; do [[ "$digest" =~ ^[a-f0-9]{64}$ ]]; done
printf '%s  %s\n' "$sidecar_sha" "$sidecar" | sha256sum --check --status
output="$work/captures-$receipt_sha"
if [[ -d "$output" ]]; then
  exec "$runtime/venv/bin/python" "$run_dir/package_sds_captures.py" \
    "$output" "$receipt_sha" "$proxy_sha"
fi

stage=$(mktemp -d "$work/capture-download.XXXXXXXX")
archive="$stage/archive"
mkdir "$stage/extracted"
"$runtime/venv/bin/python" "$runtime/checkout/.agents/skills/tennis-drive/scripts/drive.py" \
  --rclone-bin "$runtime/opt/system/bin/rclone" --timeout-seconds 1200 \
  download-tree "$remote" "$archive" --expected-manifest "$sidecar" \
  --progress-file "$stage/drive-progress.json"
tar -I zstd --extract --no-same-owner --no-same-permissions \
  --file "$archive/captures.tar.zst" --directory "$stage/extracted"
"$runtime/venv/bin/python" "$run_dir/package_sds_captures.py" \
  "$stage/extracted" "$receipt_sha" "$proxy_sha" > "$stage/verified.json"
mv -T "$stage/extracted" "$output"
cat "$stage/verified.json"
