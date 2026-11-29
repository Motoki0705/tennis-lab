#!/bin/bash
# run-i2931-parent-cli-profile-baseline: the commands used on 2026-11-30.
# Run from the branch checkout (claude/2903-c1-profiling). The measured
# revision de541b2b6 (tree 7a178f87b) was 974ae7266 before its message was
# reworded; the driver reaped processes in launch order at that revision, so
# wall times come from the metrics field process_elapsed_seconds.
set -u
PY=.venv/bin/python
D=tests/benchmarks/agents_ops/parent_profile.py
OUT=${OUT:-/tmp/parent-profile}

# 1. Baseline of the branch (summary-branch.json): 324 processes, about 33 min.
$PY $D --checkout . --revision de541b2b6cf8ed2043077871838089cff98595cf --output "$OUT/branch" \
  --condition 5:50:warm:3 --condition 5:0:warm:1 --condition 5:200:warm:1 \
  --condition 5:50:cold:1 --condition 1:50:warm:3 --condition 10:50:warm:1 \
  --no-metrics-repeats 3 --profile-concurrency 5 --profile-latency-ms 50

# 2. main with the same driver (summary-main.json).
$PY $D --checkout . --revision 6f80e1763f76f01d2e07d49ac281e3d6561f60c7 --output "$OUT/main" \
  --condition 1:50:warm:3 --condition 5:50:warm:3 --condition 10:50:warm:1

# 3. Metrics overhead (overhead.json): branch and main alternately, twice.
for rev in bca80dcc34eaa1e7d12d44dd0dd51d56ade5d927 6f80e1763f76f01d2e07d49ac281e3d6561f60c7 \
           bca80dcc34eaa1e7d12d44dd0dd51d56ade5d927 6f80e1763f76f01d2e07d49ac281e3d6561f60c7; do
  $PY $D --checkout . --revision "$rev" --output "$OUT/overhead-$(date +%s%N)" \
    --commands status,merge-status,wait-worker --condition 1:0:warm:1 --no-metrics-repeats 5
done

# 4. Registry primitives (primitives.jsonl) on the seeded records of step 1.
PARENTS="$OUT/branch/seed/base/state/tennis-lab-agents/parent-sessions/parents"
$PY knowledge/runs/run-i2931-parent-cli-profile-baseline/py_primitives.py "$PARENTS"
# The Rust side (serde =1.0.228, serde_json =1.0.149, release build) is in the
# result comment of issue #2931: cargo build --release --offline, then run the
# binary with "$PARENTS".

# 5. Real host, read-only commands (host-metrics.jsonl), three times each.
# The run used the documented form `PYTHONPATH=.agents/ops $PY -m parent`; the
# entry file below is the same module and puts .agents/ops on sys.path itself.
for i in 1 2 3; do
  for command in status merge-status; do
    PARENT_METRICS_FILE="$OUT/host-metrics.jsonl" \
      $PY .agents/ops/parent/__main__.py --repo Motoki0705/tennis-lab --parent 2903 "$command" > /dev/null
  done
done
