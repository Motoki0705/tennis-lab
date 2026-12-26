#!/bin/bash
# Run via tennis-colab exec --script. Only the published camera utilities are loaded.
set -euo pipefail
work=$(mktemp -d)
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
df -B1 --output=avail /content
grep '^MemTotal:' /proc/meminfo
if test -f /sys/fs/cgroup/memory.max; then cat /sys/fs/cgroup/memory.max; fi
# Only read the zone of our allocated VM. A missing zone does not authorize H3.
if zone=$(curl --noproxy '*' -fsS --max-time 4 -H 'Metadata-Flavor: Google' \
    http://metadata.google.internal/computeMetadata/v1/instance/zone); then
    printf 'zone=%s\n' "${zone##*/}"
else
    echo 'zone=unknown'
fi
python3 -m venv --system-site-packages --without-pip .venv
python3 -m pip install --no-deps --disable-pip-version-check --target "$work" roma==1.5.4
curl --fail --silent --show-error --max-time 30 -o "$work/geometry.py" \
  https://raw.githubusercontent.com/Stability-AI/stable-virtual-camera/fe19948e9b7bea261ab2db780a59656131404a83/seva/geometry.py
curl --fail --silent --show-error --max-time 30 -o "$work/cameras.py" \
  https://raw.githubusercontent.com/phai-lab/ViewNext/15568e71b1a188d24212b555874e6ac6c6a45182/diffsynth/nvs/cameras.py
.agents/skills/tennis-drive/scripts/drive.py download \
    data/synthetic_data_generation/court-nvs-i5058-v1/inputs.tar "$work/inputs.tar"
echo "f379dca3529090fb8e07cf540ad88cad5433314f32218f1de874e47b815a6b00  $work/inputs.tar" | sha256sum -c -
mkdir "$work/inputs"
tar -xf "$work/inputs.tar" -C "$work/inputs"
PYTHONPATH="$work" .venv/bin/python -m src.synthetic_data_generation.novel_view.camera_check "$work/inputs" "$work"
