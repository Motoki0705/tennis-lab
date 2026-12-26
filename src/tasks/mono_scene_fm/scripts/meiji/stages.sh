# Functions for the GPU stages of the people. Sourced by the job scripts, which set
# ``root``, ``out`` and ``ckpt``.
stage() {
    local start=$SECONDS
    "$root/venv/bin/python" -u -m "src.tasks.mono_scene_fm.multiview.$1" "${@:2}" \
        --external "$root/checkout/third_party" --checkpoints "$ckpt"
    echo "[people] $1 $2 ${*: -1}: $((SECONDS - start)) s"
}
through_local_disk() {
    # NAME STAGE ARGS... The shared disk (NFS) has no rename that refuses to replace, so
    # the stage is published on the local disk and copied. A failure keeps the local result.
    local scratch name=$1
    shift
    mkdir -p "/var/tmp/$USER"
    scratch=$(mktemp -d "/var/tmp/$USER/people-$name.XXXXXX")
    trap 'echo "[people] kept on $(hostname): '"$scratch"'" >&2' EXIT
    stage "$@" --output "$scratch/$name"
    [[ ! -e $out/$name && ! -e $out/$name.partial ]]
    cp -r "$scratch/$name" "$out/$name.partial"
    (cd "$scratch/$name" && find . -type f -print0 | sort -z | xargs -0 sha256sum) > "$scratch/SHA256SUMS"
    (cd "$out/$name.partial" && sha256sum --quiet --strict -c "$scratch/SHA256SUMS")
    [[ $(find "$out/$name.partial" -type f | wc -l) == $(wc -l < "$scratch/SHA256SUMS") ]]
    # The directory gets its final name only after every file agreed.
    mv -T "$out/$name.partial" "$out/$name"
    trap - EXIT
    echo "[people] $name: $(wc -l < "$scratch/SHA256SUMS") files copied and verified"
    rm -r "$scratch"
}
