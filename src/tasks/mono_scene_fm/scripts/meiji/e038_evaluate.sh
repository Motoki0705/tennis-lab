#!/usr/bin/env bash
# The evaluation of E038, see rollout/evaluate.py and rollout/README.md.
#   generate steps|seeds|report RUN_ID --training NAME --rule RULE [--drawn STEPS]
#       [--second STEPS] [--trial]      on the gpu queue. The same words go on.
#   score DIRECTORY --workers NUMBER    on the cpu queue, and its tables
set -euo pipefail
umask 077
: "${LSB_JOBID:?}" "${TENNIS_MEIJI_IA_OUTPUT_DIR:?}"
root=${TENNIS_MEIJI_IA_ROOT:?}
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 PYTORCH_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
run=("$root/venv/bin/python" -u -m)
case "${LSB_QUEUE:-}:${1:-}" in
    gpu:generate)
        drawing="$root/cache/nvdiffrast-0.4.0"
        (cd "$drawing" && sha256sum --quiet -c installed.sha256)
        export PYTHONPATH="$drawing:$PYTHONPATH"
        exec "${run[@]}" src.tasks.mono_scene_fm.rollout.evaluate "$@" ;;
    cpu:score)
        "${run[@]}" src.tasks.mono_scene_fm.rollout.evaluate "$@"
        exec "${run[@]}" src.tasks.mono_scene_fm.rollout.results \
            "$TENNIS_MEIJI_IA_OUTPUT_DIR" --output "$TENNIS_MEIJI_IA_OUTPUT_DIR/tables" ;;
    *) echo "Not on this queue: ${LSB_QUEUE:-} $*" >&2; exit 2 ;;
esac
