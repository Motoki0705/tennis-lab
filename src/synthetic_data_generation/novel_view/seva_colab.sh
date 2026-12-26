#!/bin/bash
# Invoke via colab.py exec --script with --persist on the argument directory.
set -euo pipefail
output=${1:?expected fresh output directory}
mkdir -p "$output"
date -u +%FT%TZ > "$output/begin.txt"
# Reuse the exact ray check and its verified input directory on the same T4.
source src/synthetic_data_generation/novel_view/check_gpu.sh
python3 -m pip install --no-deps --disable-pip-version-check --target "$work" \
  diffusers==0.37.1 open-clip-torch==3.2.0 kornia==0.8.2 kornia-rs==0.1.10 \
  colorama==0.4.6 ftfy==6.3.1 timm==1.0.29
git init -q "$work/upstream"
git -C "$work/upstream" remote add origin https://github.com/Stability-AI/stable-virtual-camera.git
commit=$(.venv/bin/python -c 'from src.synthetic_data_generation.novel_view.seva_run import SEVA_COMMIT; print(SEVA_COMMIT)')
git -C "$work/upstream" fetch --quiet --depth=1 --filter=blob:none origin "$commit"
git -C "$work/upstream" sparse-checkout set --cone seva
git -C "$work/upstream" checkout -q --detach FETCH_HEAD
HF_HUB_OFFLINE=1 PYTHONPATH="$work" .venv/bin/python -u \
  -m src.synthetic_data_generation.novel_view.seva_run "$work" "$output"
date -u +%FT%TZ > "$output/end.txt"
