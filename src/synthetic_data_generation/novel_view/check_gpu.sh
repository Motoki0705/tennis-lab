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
.agents/skills/tennis-drive/scripts/drive.py download third_party/court-nvs-i5058-v1 "$work/sources"
.venv/bin/python -m src.synthetic_data_generation.novel_view.sources "$work"
ray_args=()
case "$*" in
    ""|"--trial baseline"|"--trial small-angle"|"--trial ft-512"|"--trial ft-lines-512")
        dataset=court-nvs-i5058-v1
        digest=f379dca3529090fb8e07cf540ad88cad5433314f32218f1de874e47b815a6b00
        ;;
    "--trial web")
        dataset=court-nvs-i5058-w00-v1
        digest=3f38b603b53afc719258f89cc61fbf02ae546a4a086675c30dbf4d11a10d5526
        ray_args=(--web)
        ;;
    "--train-probe")
        dataset=court-nvs-i5058-ft-probe-v1
        digest=f1767f1af654ba067cb9dfec0dcb8799e716071ee10fc0527f74905ecbb5fb8d
        ray_args=(--train-probe)
        ;;
    "--train"|"--train-lines")
        dataset=court-nvs-i5058-ft-train-v1
        digest=5f949622a3205d1abca37293b29812b5ef7ab5d78fb863b705278d22749842a3
        ray_args=(--train)
        ;;
    *) echo "Unexpected trial arguments" >&2; exit 2 ;;
esac
.agents/skills/tennis-drive/scripts/drive.py download \
    "data/synthetic_data_generation/$dataset/inputs.tar" "$work/inputs.tar"
echo "$digest  $work/inputs.tar" | sha256sum -c -
if [[ "$*" == "--train-probe" || "$*" == "--train" || "$*" == "--train-lines" ]]; then
    tar -xf "$work/inputs.tar" -C "$work"
else
    mkdir "$work/inputs"
    tar -xf "$work/inputs.tar" -C "$work/inputs"
fi
if [[ "$*" == "--train-lines" ]]; then
    .agents/skills/tennis-drive/scripts/drive.py download \
        data/synthetic_data_generation/court-nvs-i5058-frames-v1/train.json "$work/frames.json"
    echo "a1a75453c5dd12c6de9b841ba6e495d08251656b0d71f5f8833fbafbbbe18503  $work/frames.json" | sha256sum -c -
elif [[ "$*" == "--trial ft-lines-512" ]]; then
    .agents/skills/tennis-drive/scripts/drive.py download \
        data/synthetic_data_generation/court-nvs-i5058-frames-v1/validation.json "$work/frames.json"
fi
PYTHONPATH="$work" .venv/bin/python -m src.synthetic_data_generation.novel_view.camera_check "$work/inputs" "$work" "${ray_args[@]}"
