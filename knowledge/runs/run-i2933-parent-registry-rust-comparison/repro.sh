#!/bin/bash
# Run from a checkout of the measured C6 commit with its shared project venv.
# Usage: bash /path/to/repro.sh <new-output-directory> [all|status-abba]
set -euo pipefail

baseline=b3356377e51d4e7e9d9de19480bbb19f6592f286
candidate=5045137437889a52b68cbe2cda3975b9bfb7e140
driver=tests/benchmarks/agents_ops/parent_profile.py
driver_sha256=1b0374a5a8dc652fdcb568b2737aa4dae33bbaa02cafdd4a0b83bd64fd138f8a
python=.venv/bin/python
cargo=${CARGO:-$HOME/.cargo/bin/cargo}
manifest=.agents/ops/native/Cargo.toml
target=.native/target

mode=${2:-all}
case "$mode" in
    all) conditions=(--condition 5:50:warm:3 --condition 1:50:warm:3 --condition 10:50:warm:1) ;;
    status-abba)
        # The zero-repeat c10 condition keeps the same ten seed parents.
        conditions=(--commands status --condition 5:50:warm:6 --condition 10:50:warm:0)
        ;;
    *) echo "unknown measurement mode: $mode" >&2; exit 2 ;;
esac
if [[ "$(git rev-parse HEAD)" != "$candidate" ]]; then
    echo "run from the measured C6 checkout ($candidate)" >&2
    exit 2
fi
git cat-file -e "$baseline^{commit}"
printf '%s  %s\n' "$driver_sha256" "$driver" | sha256sum --check

out=$(realpath --canonicalize-missing "${1:?specify a new output directory}")
mkdir "$out"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export XDG_STATE_HOME="$out/state"
unset CLAUDE_CODE_SESSION_ID CODEX_SESSION_ID CODEX_THREAD_ID

record_environment() {
    "$python" -c 'import importlib.metadata as m, json, sys; print(json.dumps({"python":sys.version, "packages":sorted((d.metadata["Name"],d.version) for d in m.distributions())}, sort_keys=True))'
}

sample() {
    {
        printf '%s ' "$1"
        date -Is
        cat /proc/pressure/cpu /proc/pressure/io /proc/loadavg
    } | tee -a "$out/host.txt"
}

measure() {
    local label=$1 revision=$2
    local native=()
    if [[ "$revision" == "$candidate" ]]; then
        native=(--registry-binary "$out/tl-registry")
    fi
    sample "$label start"
    "$python" "$driver" --checkout "$PWD" --revision "$revision" --output "$out/$label" \
        "${native[@]}" "${conditions[@]}"
    sample "$label end"
}

"$cargo" build --manifest-path "$manifest" --target-dir "$target" --release --locked --offline -p tl-registry
install --mode=755 "$target/release/tl-registry" "$out/tl-registry"
sha256sum "$out/tl-registry"
record_environment > "$out/environment-before.json"
if [[ "$mode" == status-abba ]]; then
    measure baseline-1 "$baseline"
    measure candidate-1 "$candidate"
    measure candidate-2 "$candidate"
    measure baseline-2 "$baseline"
    "$python" "$driver" --summarize "$out"/{baseline-1,candidate-1,candidate-2,baseline-2}/rows.jsonl \
        > "$out/summary.json"
else
    measure baseline "$baseline"
    measure candidate "$candidate"
    TL_REGISTRY_PRIMITIVES_STATE="$out/candidate/seed/base/state/tennis-lab-agents/parent-sessions/parents" \
        "$cargo" test --manifest-path "$manifest" --target-dir "$target" --release --locked --offline \
        -p tl-registry registry_primitives -- --ignored --nocapture | tee "$out/primitives-rust.txt"
fi
record_environment > "$out/environment-after.json"
cmp "$out/environment-before.json" "$out/environment-after.json"
