#!/usr/bin/env bash
# Source from Bash before starting a job. LSF retains control of GPU visibility.

_tennis_meiji_ia_env() {
    local work_root="${TENNIS_MEIJI_IA_ROOT:-/hpc_share/$(id -un)}"
    local tools="$work_root/opt" cache="$work_root/cache" extension_dir=
    local toolkit compiler job_path compat
    toolkit="$tools/cuda/usr/local/cuda-13.2"
    compiler="/opt/rh/gcc-toolset-11/root/usr/bin"
    compat="$toolkit/compat"

    if [[ "${1:-}" != --bootstrap ]]; then
        if ! IFS= read -r extension_dir < "$cache/extension-path" ||
            [[ "$extension_dir" != "$work_root/checkout/outputs/dino_extension/"* ]] ||
            [[ "$(realpath -e -- "$extension_dir")" != "$extension_dir" ]] ||
            [[ ! -r "$extension_dir/lib/MultiScaleDeformableAttention.so" ||
               ! -r "$extension_dir/lib/tennis_lab_compressed_time_local_cuda.so" ||
               ! -r "$compat/libcuda.so.1" || ! -x "$work_root/venv/bin/python" ]]; then
            printf 'meiji-ia environment incomplete; run bootstrap.sh for this root\n' >&2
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

    job_path="$work_root/venv/bin:$tools/bin:$tools/system/bin:$toolkit/bin:$compiler"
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
    unset -f _tennis_meiji_ia_env
else
    unset -f _tennis_meiji_ia_env
    return 1
fi
