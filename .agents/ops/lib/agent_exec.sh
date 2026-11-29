#!/usr/bin/env bash
# Common headless runner. Arguments and the local result contract: README.md.
# Bash parses this whole command before running it. It never rereads the file
# while Python waits for the checkout lock before importing the runtime.
{
    set -euo pipefail
    lib_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
    if [[ ${TL_RUNTIME_GENERATION+x}${TL_RUNTIME_ROOT+x} ]]; then
        launcher="${TL_RUNTIME_HOME:-$HOME/.local/state/tennis-lab-agents/runtime}/bin/tl"
        if [[ ${TL_RUNTIME_GENERATION+x} ]]; then
            exec "$launcher" --generation "$TL_RUNTIME_GENERATION" agent-runtime "$@"
        fi
        exec "$launcher" --dev "$TL_RUNTIME_ROOT" agent-runtime "$@"
    fi
    exec "$lib_dir/../../../.venv/bin/python" "$lib_dir/agent_runtime.py" "$@"
}
