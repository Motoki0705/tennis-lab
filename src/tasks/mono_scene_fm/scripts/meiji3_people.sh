#!/usr/bin/env bash
# E028: GPU stages of the two players on the local training queue.
# Usage: meiji3_people.sh engines|observe|recover ROOT EXTERNAL [VIDEOS_SHA256 [--trial]]
# ROOT holds meiji3-rectified-v1/ and receives engines/ and people/.
# EXTERNAL holds the initialized DINO and dinov3 submodules.
set -euo pipefail

stage=$1 root=$(realpath -e "$2") external=$(realpath -e "$3")
shift 3
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
python=.venv/bin/python
engines="$root/engines"

bundle() { # name model batch [export options]
    local target="$engines/$1" work="$engines/.$1.partial" model=$2 batch=$3
    shift 3
    if [[ -e $target ]]; then
        echo "exists: $target"
        return
    fi
    if [[ -e $work ]]; then
        echo "An earlier build stopped here, inspect and remove it: $work" >&2
        exit 1
    fi
    "$python" -m src.tennis_scene.scripts.tensorrt export "$model" "$work" \
        --override "paths.external_asset_root=$external" "$@"
    "$python" -m src.tennis_scene.scripts.tensorrt build "$work" \
        --opt-batch "$batch" --max-batch "$batch"
    mv -T "$work" "$target"
}

case $stage in
engines)
    mkdir -p "$engines"
    bundle dino-750x1333-b1-2 dino 2 --image-size 750 1333
    bundle vitpose-256x192-b1-8 vitpose 8
    # The defaults of the standard recipe, copied because paths may not be links.
    while read -r from to; do
        [[ -e $engines/$to ]] && continue
        mkdir -p "$(dirname "$engines/$to")"
        cp -rL "ckpt/tensorrt/$from" "$engines/$to"
    done <<'COPIES'
clip/256x128/b1-16 clip-256x128-b1-16
hmr2/256x256/b1-16 tensorrt/hmr2/256x256/b1-16
gvhmr/l2-177-2048/b1-4 tensorrt/gvhmr/l2-177-2048/b1-4
COPIES
    ;;
observe | recover)
    digest=$1
    shift
    if [[ $stage == observe ]]; then
        # Repeating the command continues with the unfinished clips.
        extra=(--output "$root/people/observations")
    else
        extra=(--players "$root/people/players" --output "$root/people/bodies")
    fi
    exec "$python" -u -m src.tasks.mono_scene_fm.multiview.people "$stage" \
        --videos "$root/meiji3-rectified-v1" --videos-sha256 "$digest" \
        --external "$external" --engines "$engines" "${extra[@]}" "$@"
    ;;
*)
    echo "Unknown stage: $stage" >&2
    exit 2
    ;;
esac
