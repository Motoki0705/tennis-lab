#!/usr/bin/env bash
# Read-only literature and video experiments. Arguments and the local result contract: README.md.
# The runner itself is the research-run entry, always started through tl:
# a process launched by tl keeps its generation or development tree, and any
# other caller runs the active generation (.agents/ops/native/README.md).
{
    set -euo pipefail
    if [[ ${TL_RUNTIME_GENERATION+x}${TL_RUNTIME_ROOT+x} ]]; then
        launcher="${TL_RUNTIME_HOME:-$HOME/.local/state/tennis-lab-agents/runtime}/bin/tl"
        if [[ ${TL_RUNTIME_GENERATION+x} ]]; then
            exec "$launcher" --generation "$TL_RUNTIME_GENERATION" research-run "$@"
        fi
        exec "$launcher" --dev "$TL_RUNTIME_ROOT" research-run "$@"
    fi
    exec "$HOME/.local/bin/tl" research-run "$@"
}
