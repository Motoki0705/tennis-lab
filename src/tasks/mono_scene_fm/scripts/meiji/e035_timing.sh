#!/usr/bin/env bash
# E035: what drawing, encoding, decoding and an update of the network cost (timing), or
# the windows of the encoder that ``Redraw`` runs (windows), or the stored frames (film).
# Each stage is a process of its own and leaves one JSON file per item. A failed stage
# does not keep the next one from running, but the job then ends with an error.
set -uo pipefail
umask 077
: "${LSB_JOBID:?}" "${TENNIS_MEIJI_IA_OUTPUT_DIR:?}"
[[ ${LSB_QUEUE:-} == gpu && $# == 1 && $1 =~ ^(timing|windows|film)$ ]] || exit 2
root=${TENNIS_MEIJI_IA_ROOT:?}
out=${TENNIS_MEIJI_IA_OUTPUT_DIR:?}
shared="/hpc_share/$USER"
data="$shared/data/mono_scene_fm/allmatch-v1"
cache="$shared/qwen4-4891/cache"  # where E005 put the encoders and their code
drawing="$root/cache/nvdiffrast-0.4.0"
(cd "$drawing" && sha256sum --quiet -c installed.sha256) || exit 1
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 PYTORCH_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
export PYTHONPATH="$PWD:$drawing${PYTHONPATH:+:$PYTHONPATH}"
failed=()
stage() {
    local name=$1 start=$SECONDS
    shift
    "$root/venv/bin/python" -u -m "$@" --output "$out/$name" || failed+=("$name")
    echo "[timing] $name: $((SECONDS - start)) s"
}
if [[ $1 == windows ]]; then
    stage windows src.tasks.mono_scene_fm.redraw.windows \
        --allmatch "$data" --cache "$cache" --checkpoints "$shared/ckpt"
elif [[ $1 == film ]]; then
    stage film src.tasks.mono_scene_fm.redraw.timing --only film \
        --allmatch "$data" --cache "$cache" --checkpoints "$shared/ckpt"
else
    stage redraw src.tasks.mono_scene_fm.redraw.timing \
        --allmatch "$data" --cache "$cache" --checkpoints "$shared/ckpt"
    stage network src.tasks.mono_scene_fm.selfcorrect.timing \
        --allmatch "$data" --checkpoints "$shared/ckpt"
fi
if (( ${#failed[@]} )); then
    echo "[timing] failed: ${failed[*]}" >&2
    exit 1
fi
