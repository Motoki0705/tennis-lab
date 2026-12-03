#!/usr/bin/env bash
# Source from Bash before starting a job. LSF retains control of GPU visibility.

_tennis_meiji_ia_hash_artifacts() (
    local work_root=$1 extension=$2 toolkit=$3
    local compat="$toolkit/compat" artifact resolved result
    local LC_ALL=C
    local -a executables=(venv/bin/python opt/system/bin/{ffmpeg,rclone} opt/bin/{uv,ninja} "$toolkit/bin/nvcc")
    local -A digests=()
    cd -- "$work_root" || return 1
    for artifact in "${executables[@]}"; do
        if [[ ! -x "$artifact" ]]; then
            printf 'meiji-ia environment incomplete: executable %s is unavailable\n' "$artifact" >&2
            return 1
        fi
    done
    for artifact in "$compat"/{libcuda.so.1,libnvidia-nvvm.so.4,libnvidia-ptxjitcompiler.so.1}; do
        if [[ ! -r "$artifact" ]]; then
            printf 'meiji-ia environment incomplete: library %s is unavailable\n' "$artifact" >&2
            return 1
        fi
    done
    for artifact in "${executables[@]}" venv/pyvenv.cfg \
        "$extension/lib/"{MultiScaleDeformableAttention,tennis_lab_compressed_time_local_cuda}.so \
        "$compat"/*.so*; do
        if ! resolved=$(realpath -e -- "$artifact") ||
            [[ "$resolved" != "$work_root/"* || ! -f "$resolved" || ! -s "$resolved" || ! -r "$resolved" ]]; then
            printf 'meiji-ia environment incomplete: invalid artifact %s\n' "$artifact" >&2
            return 1
        fi
        if [[ -z "${digests[$resolved]:-}" ]]; then
            result=$(sha256sum < "$resolved") || return 1
            digests["$resolved"]="${result%% *}"
        fi
        printf '%s  %s\n' "${digests[$resolved]}" "$artifact"
    done
)

_tennis_meiji_ia_env() {
    local mode="${1:-}"
    local work_root="${TENNIS_MEIJI_IA_ROOT:-/hpc_share/$(id -un)}"
    local tools="$work_root/opt" cache="$work_root/cache" extension_dir=
    local toolkit compiler job_path compat checksums
    local manifest="$cache/job-artifacts.sha256"
    toolkit="$tools/cuda/usr/local/cuda-13.2"
    compiler="/opt/rh/gcc-toolset-11/root/usr/bin"
    compat="$toolkit/compat"

    if [[ "$mode" != --bootstrap ]]; then
        if [[ ! -f "$cache/extension-path" || -L "$cache/extension-path" ]] ||
            ! IFS= read -r extension_dir < "$cache/extension-path" ||
            [[ "$extension_dir" != "$work_root/checkout/outputs/dino_extension/"* ]] ||
            [[ "$(realpath -e -- "$extension_dir")" != "$extension_dir" ]]; then
            printf 'meiji-ia environment incomplete; run bootstrap.sh for this root\n' >&2
            return 1
        fi
        if [[ "$mode" != --record && ( ! -s "$manifest" || -L "$manifest" || ! -f "$manifest" ) ]]; then
            printf 'meiji-ia environment incomplete: job-artifacts.sha256 is unavailable\n' >&2
            return 1
        fi
        checksums=$(_tennis_meiji_ia_hash_artifacts "$work_root" "${extension_dir#"$work_root/"}" "${toolkit#"$work_root/"}") ||
            return 1
        if [[ "$mode" == --record ]]; then
            printf '%s\n' "$checksums"
            return 0
        fi
        if [[ "$checksums" != "$(< "$manifest")" ]]; then
            printf 'meiji-ia environment checksum mismatch; run bootstrap.sh for this root\n' >&2
            return 1
        fi
        export PYTHONPATH="$extension_dir/lib"
        export TENNIS_LAB_DINO_EXTENSION="$PYTHONPATH/MultiScaleDeformableAttention.so"
    fi

    export TENNIS_MEIJI_IA_ROOT="$work_root"
    export UV_PROJECT_ENVIRONMENT="$work_root/venv" UV_CACHE_DIR="$cache/uv"
    export UV_PYTHON_INSTALL_DIR="$tools/python" UV_PYTHON_BIN_DIR="$tools/bin" UV_LINK_MODE=copy
    export UV_TOOL_DIR="$tools/uv-tools" UV_TOOL_BIN_DIR="$tools/bin"
    export XDG_CACHE_HOME="$cache" XDG_CONFIG_HOME="$cache/config"
    export XDG_DATA_HOME="$cache/share" XDG_STATE_HOME="$cache/state" TMPDIR="$cache/tmp"
    export HF_HOME="$cache/huggingface" HF_HUB_CACHE="$cache/huggingface/hub"
    export TORCH_HOME="$cache/torch" TORCH_EXTENSIONS_DIR="$cache/torch_extensions"
    export TRITON_CACHE_DIR="$cache/triton" CUDA_CACHE_PATH="$cache/cuda"
    export MPLCONFIGDIR="$cache/matplotlib" PYTHONNOUSERSITE=1
    export CUDA_HOME="$toolkit" TORCH_CUDA_ARCH_LIST=8.0
    export CC="$compiler/gcc" CXX="$compiler/g++"

    job_path="$tools/system/bin:$work_root/venv/bin:$tools/bin:$toolkit/bin:$compiler"
    case "${PATH:-}" in
        "$job_path"|"$job_path":*) ;;
        *) export PATH="$job_path${PATH:+:$PATH}" ;;
    esac
    case "${LD_LIBRARY_PATH:-}" in
        "$compat"|"$compat":*) ;;
        *) export LD_LIBRARY_PATH="$compat${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" ;;
    esac
}

if _tennis_meiji_ia_env "${1:-}"; then
    unset -f _tennis_meiji_ia_env _tennis_meiji_ia_hash_artifacts
else
    unset -f _tennis_meiji_ia_env _tennis_meiji_ia_hash_artifacts
    return 1
fi
