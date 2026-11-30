#!/bin/sh
set -eu

case ${1-} in
    --hook=pre-invocation|--hook=status-line)
        if [ "${TENNIS_LAB_AGY_PARENT:-}" != 1 ]; then
            if [ "$1" = --hook=pre-invocation ]; then
                printf '%s\n' '{}'
            fi
            exit 0
        fi
        ;;
esac

launcher="$HOME/.local/bin/tl"
if [ ! -x "$launcher" ]; then
    printf '%s\n' 'agy parent: ~/.local/bin/tl is required; see .agents/ops/native/README.md' >&2
    exit 78
fi

case ${1-} in
    --hook=pre-invocation|--hook=status-line)
        exec "$launcher" herdr-agy-hook "${1#--hook=}"
        ;;
    *)
        exec "$launcher" herdr-agy-tui "$@"
        ;;
esac
