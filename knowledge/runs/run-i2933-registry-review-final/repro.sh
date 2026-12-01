#!/bin/bash
# Run from the measured candidate checkout with its project venv.
# Usage: bash /path/to/repro.sh <new-output-directory>
set -euo pipefail

baseline=f4fe92dca0b6f77cccde0358a8b45d2a9e34177a
candidate=e3213821d856a14bf0eeda975fbc44fe460d31ff
driver=tests/benchmarks/agents_ops/parent_profile.py
python=.venv/bin/python
cargo=${CARGO:-$HOME/.cargo/bin/cargo}

if [[ "$(git rev-parse HEAD)" != "$candidate" ]]; then
    echo "run from the measured checkout ($candidate)" >&2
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

# The zero-repeat c10 condition keeps the same 68 seed records.
conditions=(--commands status,wait-worker,merge-status,register,delegate,review-request --condition 5:50:warm:3 --condition 10:50:warm:0)
record_environment > "$out/environment-before.json"
sample 'baseline start'
"$python" "$driver" --checkout "$PWD" --revision "$baseline" --output "$out/baseline" "${conditions[@]}"
sample 'baseline end'
sample 'candidate start'
"$python" "$driver" --checkout "$PWD" --revision "$candidate" --output "$out/candidate" --registry-binary "$native" "${conditions[@]}"
sample 'candidate end'
record_environment > "$out/environment-after.json"
cmp "$out/environment-before.json" "$out/environment-after.json"
