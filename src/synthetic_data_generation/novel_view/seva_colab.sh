#!/bin/bash
# Invoke via colab.py exec --script with --persist on the argument directory.
set -euo pipefail
output=${1:?expected fresh output directory}
shift
mkdir -p "$output"
date -u +%FT%TZ > "$output/begin.txt"
# Reuse the exact ray check and its verified input directory on the same T4.
source src/synthetic_data_generation/novel_view/check_gpu.sh
python3 -m pip install --no-deps --disable-pip-version-check --target "$work" \
  diffusers==0.37.1 open-clip-torch==3.2.0 kornia==0.8.2 kornia-rs==0.1.10 \
  colorama==0.4.6 ftfy==6.3.1 timm==1.0.29
module=src.synthetic_data_generation.novel_view.seva_run
if [[ "$*" == "--train-probe" || "$*" == "--train" || "$*" == "--train-lines" ]]; then
    module=src.synthetic_data_generation.novel_view.seva_train
fi
HF_HUB_OFFLINE=1 PYTHONPATH="$work" .venv/bin/python -u -m "$module" "$work" "$output" "$@"
date -u +%FT%TZ > "$output/end.txt"
