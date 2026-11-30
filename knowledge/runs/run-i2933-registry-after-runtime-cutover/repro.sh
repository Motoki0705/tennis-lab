#!/bin/bash
# Run from the measured implementation checkout with its project venv.
# Usage: bash /path/to/repro.sh <new-output-directory> [pair|register-profile]
set -euo pipefail

baseline=f4fe92dca0b6f77cccde0358a8b45d2a9e34177a
candidate=72e0e6a51371c74237679cd3a86aa76cb7551641
driver=tests/benchmarks/agents_ops/parent_profile.py
python=.venv/bin/python
cargo=${CARGO:-$HOME/.cargo/bin/cargo}
mode=${2:-pair}

if [[ "$(git rev-parse HEAD)" != "$candidate" ]]; then
    echo "run from the measured C5 + C6 checkout ($candidate)" >&2
    exit 2
fi
git cat-file -e "$baseline^{commit}"
printf '%s  %s\n' 05aadfcf493e89ff7eadb45d3594e2fd2b1dca8caca30e72b98096b6eab99a53 "$driver" | sha256sum --check
out=$(realpath --canonicalize-missing "${1:?specify a new output directory}")
mkdir "$out"

export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export XDG_STATE_HOME="$out/state"
unset CLAUDE_CODE_SESSION_ID CLAUDE_CODE_PARENT_SESSION_ID CLAUDE_CODE_AGENT_ID
unset CODEX_SESSION_ID CODEX_THREAD_ID PYTEST_ADDOPTS

"$cargo" build --manifest-path .agents/ops/native/Cargo.toml \
    --target-dir .native/target --locked --offline --release --package tl-registry
native="$out/tl-registry"
install --mode=755 .native/target/release/tl-registry "$native"
sha256sum "$native"

record_environment() {
    "$python" -c 'import importlib.metadata as m, json, sys; print(json.dumps({"python": sys.version, "packages": sorted((d.metadata["Name"], d.version) for d in m.distributions())}, sort_keys=True))'
}

sample() {
    {
        printf '%s ' "$1"
        date -Is
        cat /proc/pressure/cpu /proc/pressure/io /proc/loadavg
    } | tee -a "$out/host.txt"
}

measure() {
    local label=$1 rev=$2
    shift 2
    sample "$label start"
    "$python" "$driver" --checkout "$PWD" --revision "$rev" --output "$out/$label" "$@"
    sample "$label end"
}

record_environment > "$out/environment-before.json"
case "$mode" in
    pair)
        # The zero-repeat c10 condition preserves the 68-record fixture size.
        conditions=(--commands register,delegate,review-request --condition 5:50:warm:3 --condition 10:50:warm:0)
        measure baseline "$baseline" "${conditions[@]}"
        measure candidate "$candidate" --registry-binary "$native" "${conditions[@]}"
        ;;
    register-profile)
        measure candidate "$candidate" --registry-binary "$native" \
            --commands register --condition 5:50:warm:6 --condition 10:50:warm:0 \
            --profile-concurrency 5 --profile-clocks cpu
        ;;
    *) echo "unknown measurement mode: $mode" >&2; exit 2 ;;
esac
record_environment > "$out/environment-after.json"
cmp "$out/environment-before.json" "$out/environment-after.json"
