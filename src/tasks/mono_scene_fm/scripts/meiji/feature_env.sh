#!/usr/bin/env bash
# Run the new backbones without changing the pinned venv or the Qwen4 launch.
set -euo pipefail
umask 077
export PYTHONDONTWRITEBYTECODE=1 USE_HUB_KERNELS=0 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTORCH_ALLOC_CONF=expandable_segments:True
extra=()
if [[ $1 == local ]]; then
    [[ $# == 2 ]] || exit 2
    extra=(--local "$2")
    set -- smoke q35
    python_bin=.venv/bin/python
    data=data
    cache="${XDG_CACHE_HOME:-$HOME/.cache}/tennis-lab/4891"
    hf="${QWEN35_CACHE:-$HOME/.cache/huggingface/hub}"
    m5="$PWD/../lead-4759-qa-expand/outputs"
    export QWEN4_CACHE="$m5/hf/hub"
else
    : "${LSB_JOBID:?}" "${TENNIS_MEIJI_IA_OUTPUT_DIR:?}" "${TENNIS_MEIJI_IA_DRIVE_OUTPUTS:?}"
    [[ ${LSB_QUEUE:-} == gpu ]] || exit 2
    [[ $# == 2 || ( $# == 3 && $1 == all && $2 == vjepa && $3 == web ) ||
        ( $# == 3 && $1 =~ ^(subset|all)$ && $2 == vjepa && $3 == meiji3 ) ||
        ( $# == 4 && $1 == all && $2 == vjepa && $3 == allmatch ) ||
        ( $# == 3 && $1 == all && $2 == vjepab && $3 =~ ^allmatch(-mirrored)?$ ) ]] || exit 2
    root=${TENNIS_MEIJI_IA_ROOT:?}
    python_bin="$root/venv/bin/python"
    data="/hpc_share/$USER/data/4891-match001-v1"
    cache="$root/cache"
    hf="/hpc_share/$USER/eval-3388/cache/hf"
    m5="/hpc_share/$USER/m5-4759"
    export QWEN4_CACHE="$hf"
    if [[ ${3:-} == web ]]; then
        # E026: tables and calibrations, and the original JPEG shards beside them.
        data="/hpc_share/$USER/data"
        extra=(--web "$data/mono_scene_fm/web-fixed34-v1")
        set -- "$1" "$2"
    elif [[ ${3:-} == meiji3 ]]; then
        # E028: inputs/ and the lens-free videos/ of the three-camera recordings.
        extra=(--meiji "/hpc_share/$USER/data/mono_scene_fm/meiji3")
        set -- "$1" "$2"
    elif [[ $2 == vjepab ]]; then
        # E035: all 795 views in one version, or the 640 training views in the mirror.
        extra=(--allmatch "/hpc_share/$USER/data/mono_scene_fm/allmatch-v1")
        if [[ $3 == allmatch-mirrored ]]; then extra+=(--mirrored); fi
        cache="/hpc_share/$USER/qwen4-4891/cache"
        set -- "$1" "$2"
    elif [[ ${3:-} == allmatch ]]; then
        # One share of the clips that had no features. The encoder and its code stay where
        # E005 put them, whatever work root runs the job. Their SHA-256 are checked.
        extra=(--allmatch "/hpc_share/$USER/data/mono_scene_fm/allmatch-v1" --part "$4")
        cache="/hpc_share/$USER/qwen4-4891/cache"
        set -- "$1" "$2"
    fi
fi
if [[ $2 == q35 || $2 == q38 ]]; then
    fla="$cache/fla-0.6.2"
    [[ -d "$m5/m5-overlay/transformers" && -d "$fla/fla" && -d "$hf" ]]
    (cd "$fla" && sha256sum --quiet -c wheels-installed.sha256)
    export TIKTOKEN_CACHE_DIR="$cache/tiktoken-4891"
    export PYTHONPATH="$PWD:$fla:$m5/m5-overlay${PYTHONPATH:+:$PYTHONPATH}"
    extra+=(--weight-cache "$cache")
    cache=$hf
fi
exec "$python_bin" -u -m src.tasks.mono_scene_fm.features.run "$@" --data "$data" --cache "$cache" "${extra[@]}"
