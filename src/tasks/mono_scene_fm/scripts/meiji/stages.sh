# A GPU stage of the people. Sourced by the job scripts, which set ``root`` and ``ckpt``.
stage() {
    local start=$SECONDS
    "$root/venv/bin/python" -u -m "src.tasks.mono_scene_fm.multiview.$1" "${@:2}" \
        --external "$root/checkout/third_party" --checkpoints "$ckpt"
    echo "[people] $1 $2 ${*: -1}: $((SECONDS - start)) s"
}
