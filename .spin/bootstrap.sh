#!/usr/bin/env bash
# Entry point for checkouts without Python, Spin, or a virtual environment.
set -euo pipefail

usage() {
    cat <<'EOF'
Usage: bash .spin/bootstrap.sh [--profile dev-cpu|dev-gpu|scene] [--no-hooks]
                               [--allow-shared] [--assets-from DIR]
                               [--cuda-home DIR] [--cuda-arch ARCH]

Select a profile on the first run. Later runs use the profile saved in .venv.
--assets-from, --cuda-home and --cuda-arch are scene setup options.
--allow-shared permits modifying the resolved targets of shared checkout paths.
See .spin/README.md and docs/installation/README.md.
EOF
}

die() { printf 'setup: %s\n' "$*" >&2; exit 1; }

profile=
allow_shared=false
install_hooks=true
scene_options=false
setup_args=()
while (( $# )); do
    case "$1" in
        -h|--help) usage; exit 0 ;;
        --allow-shared) allow_shared=true; shift ;;
        --no-hooks) install_hooks=false; setup_args+=("$1"); shift ;;
        --profile|--assets-from|--cuda-home|--cuda-arch)
            [[ $# -ge 2 && -n $2 && $2 != --* ]] || die "$1 requires a value."
            if [[ $1 == --profile ]]; then
                profile=$2
            else
                scene_options=true
                setup_args+=("$1" "$2")
            fi
            shift 2 ;;
        --profile=*|--assets-from=*|--cuda-home=*|--cuda-arch=*)
            option=${1%%=*}
            value=${1#*=}
            [[ -n $value ]] || die "$option requires a value."
            shift
            set -- "$option" "$value" "$@" ;;
        *) die "unknown option $1; see --help." ;;
    esac
done

if ! command -v uv >/dev/null; then
    echo 'setup: uv not found. Install it from https://docs.astral.sh/uv/getting-started/installation/ and add it to PATH.' >&2
    exit 127
fi
for command in git flock realpath; do
    command -v "$command" >/dev/null || die "$command not found. On Ubuntu install git, util-linux and coreutils."
done

cd -- "${BASH_SOURCE[0]%/*}/.."
repo=$(pwd -P)
venv=$(realpath -m -- .venv)
lock="$venv.tennis-lab-setup.lock"
marker="$venv/.tennis-lab-profile"
paths=(.venv ckpt data outputs .spin "$lock"
       outputs/spin-setup outputs/dino_extension data/samples ckpt/tensorrt
       third_party third_party/DINO third_party/dinov3)
if $install_hooks; then
    git_common=$(git rev-parse --git-common-dir) || die 'cannot locate Git hooks. Run setup from a Git checkout.'
    hooks="$git_common/hooks"
    paths+=("$hooks" "$hooks/pre-commit" "$hooks/pre-commit.legacy")
fi
shared=()
for path in "${paths[@]}"; do
    requested=$(realpath -ms -- "$path") || die "cannot normalize $path."
    target=$(realpath -m -- "$path") || die "cannot resolve $path."
    if [[ -L $path || $requested != "$target" ]]; then
        shared+=("$requested -> $target")
    fi
done
if (( ${#shared[@]} )); then
    printf 'setup: shared checkout path %s\n' "${shared[@]}" >&2
    $allow_shared || die 'shared paths require explicit --allow-shared. Use an independent clone to keep them isolated.'
fi

[[ ! -L $marker ]] || die "profile record is a symlink: $marker"
# A shared venv uses the same lock from every checkout, including while uv
# creates or replaces the environment. Hold it while reading its profile.
exec {lock_fd}>>"$lock"
flock -n "$lock_fd" || die "another setup is using $venv; retry after it finishes."
if [[ -z $profile && -f $marker ]]; then
    profile=$(<"$marker")
fi
groups=(--no-default-groups --group dev)
case "$profile" in
    dev-cpu) groups+=(--no-group gpu --group cpu) ;;
    dev-gpu) groups+=(--no-group cpu --group gpu) ;;
    scene) groups+=(--no-group cpu --group gpu --extra rfdetr --extra tensorrt) ;;
    '') die 'no saved profile. Pass --profile dev-cpu, --profile dev-gpu or --profile scene.' ;;
    *) die "unknown profile '$profile'; choose dev-cpu, dev-gpu or scene." ;;
esac
if $scene_options && [[ $profile != scene ]]; then
    die '--assets-from, --cuda-home and --cuda-arch require --profile scene.'
fi

mkdir -p outputs/spin-setup
logs=$(mktemp -d "$repo/outputs/spin-setup/run.XXXXXXXX")
printf 'setup: profile %s, environment %s, logs %s\n' "$profile" "$venv" "$logs"

# Keep the checkout's Python and group selection explicit even in an active
# environment or when UV_PROJECT_ENVIRONMENT is set by the caller.
unset VIRTUAL_ENV PYTHONHOME PYTHONPATH UV_ACTIVE TENNIS_LAB_BUILD_CUDA_OPS
export UV_PROJECT_ENVIRONMENT="$venv"
export PYTHONDONTWRITEBYTECODE=1
python_version=$(<.python-version)
if uv sync --locked --python "$python_version" "${groups[@]}" >"$logs/uv-sync.log" 2>&1; then
    cat "$logs/uv-sync.log"
else
    status=$?
    cat "$logs/uv-sync.log" >&2
    printf 'setup: uv sync failed (exit %s). See %s and the system prerequisites in docs/installation/README.md#requirements.\n' \
        "$status" "$logs/uv-sync.log" >&2
    exit "$status"
fi
exec .venv/bin/python -B -m src.tennis_scene.scripts.setup_installation "$profile" "$logs" "${setup_args[@]}"
