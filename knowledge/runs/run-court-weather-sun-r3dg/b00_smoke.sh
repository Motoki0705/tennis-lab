#!/usr/bin/env bash
# Called from the fork by gpu_stage.sh under a single queue allocation and timeout.
set -euo pipefail
python="$1"
stage="$2"
request=$(realpath "$3")
cache="$stage/cache"
run() {
    local output="$1"
    shift
    "$python" -m tennis_s2 --request "$request" --output "$stage/$output" --cache "$cache" "$@"
}
if [[ $# -eq 3 ]]; then
    run geometry-first fit geometry --stop-after 2
    initial="$stage/geometry-first/geometry-000002.pt"
else
    initial=$(realpath -e "$4")
fi
run geometry-resume fit geometry --stop-after 6 --resume "$initial"
geometry="$stage/geometry-resume/geometry-000006.pt"
run visibility bake --checkpoint "$geometry"
run material fit material --stop-after 4 --initialize-from "$geometry" --smoke
run rendered render --checkpoint "$stage/material/material-000004.pt" --smoke --qa
