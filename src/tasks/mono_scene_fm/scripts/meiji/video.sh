#!/usr/bin/env bash
# One video outside every dataset: its detections, or its 3D scenes. See video/README.md.
set -euo pipefail
umask 077
: "${LSB_JOBID:?}"
[[ ${LSB_QUEUE:-} == gpu && $# -ge 2 && $2 =~ ^[a-z0-9][a-z0-9_-]*$ ]] || exit 2
root=${TENNIS_MEIJI_IA_ROOT:?}
out=${TENNIS_MEIJI_IA_OUTPUT_DIR:?}
shared="/hpc_share/$USER"
directory="$shared/data/mono_scene_fm/videos/$2"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENCV_FFMPEG_THREADS=2
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1
case "$1" in
    observe)
        [[ $# == 2 ]] || exit 2
        : "${TENNIS_LAB_DINO_EXTENSION:?}"
        args=(--external "$root/checkout/third_party" --checkpoints "$shared/ckpt"
            --ball "$root/e020/i935-mixed-ft-s42-epoch09.ckpt") ;;
    generate)
        [[ $# -ge 4 && $3 =~ ^[0-9]{8}T[0-9]{6}Z-[a-f0-9]{4}$ ]] || exit 2
        # The settings of feature_env.sh and submit_fm.sh.
        export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 USE_HUB_KERNELS=0
        export PYTORCH_ALLOC_CONF=expandable_segments:True
        args=(--cache "$root/cache" --check web_003 --images "$shared/data/ball_detection/web"
            --evaluation "$root/runs/$3/result-files" --models "${@:4}") ;;
    selfcorrect)
        [[ $# == 3 && $3 =~ ^[0-9]{8}T[0-9]{6}Z-[a-f0-9]{4}$ ]] || exit 2
        # The settings of e035_run.sh.
        drawing="$root/cache/nvdiffrast-0.4.0"
        (cd "$drawing" && sha256sum --quiet -c installed.sha256)
        export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
        export PYTORCH_ALLOC_CONF=expandable_segments:True
        export PYTHONPATH="$PWD:$drawing${PYTHONPATH:+:$PYTHONPATH}"
        args=(--evaluation "$root/runs/$3/result-files") ;;
    *) exit 2 ;;
esac
exec "$root/venv/bin/python" -u -m src.tasks.mono_scene_fm.video "$1" "$directory" \
    --output "$out" "${args[@]}"
