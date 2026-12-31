#!/usr/bin/env bash
# start_rules.sh NAME [options of rules.py]
# ``rules.py`` on the local GPU, from the root of a clean checkout. By the training queue.
set -euo pipefail
R=/mnt/wsl/tennis-data/home/kamimura/projects/tennis-lab/.worktree-outputs
C=$R/e035-preview5000/preview5000/cache
D=knowledge/research/4891-qwen4-fm/diagnosis-20270101
[[ -z $(git status --porcelain --untracked-files=no) ]]
(cd "$C/nvdiffrast-0.4.0" && sha256sum --quiet -c installed.sha256)
export PYTHONPATH="$PWD:$C/nvdiffrast-0.4.0:$C/torch215" PYTORCH_ALLOC_CONF=expandable_segments:True
export HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2
exec timeout -k 30s 3600s /home/kamimura/projects/tennis-lab/.venv/bin/python -u "$D/rules.py" \
    --local "$R/issue-4891-carry/mono_scene_fm/local" --cache "$C" \
    --checkpoints /home/kamimura/projects/tennis-lab/ckpt \
    --output "$R/issue-4891-cd-diagnosis/mono_scene_fm/local/${1:?name of the run}" "${@:2}"
