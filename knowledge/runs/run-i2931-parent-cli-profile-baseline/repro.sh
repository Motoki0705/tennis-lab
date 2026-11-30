#!/bin/bash
# run-i2931-parent-cli-profile-baseline: the commands of the 2026-11-30
# re-measurement after the review of #2946, in the order they ran.
# The driver and the measured code are one revision (REV). Run from a checkout
# whose driver, test support and ops code equal REV's: the commits after REV
# change none of them. Every summary records the driver's path, SHA-256 and
# revision. Wall time is Popen to wait4, CPU is the wait4 user+system time of
# the process and its children.
set -eu
PY=.venv/bin/python
D=tests/benchmarks/agents_ops/parent_profile.py
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REV=a5af0599318a481af9ec89f349f51fd13a5bf938
MAIN=6f80e1763f76f01d2e07d49ac281e3d6561f60c7
# The head of the formal review, and the head before the frame-stack fix.
REVIEWED=90eb8c7c8a76356b22e11fb1203ca0820729535a
BEFORE=e3b55f13622c05e28e59fdc3ba0e7e236a507c65
OUT=${OUT:-/tmp/parent-profile}
git diff --quiet "$REV" -- tests/benchmarks/agents_ops tests/support/agents_ops .agents/ops ||
  { echo "the driver or the ops code differs from $REV" >&2; exit 1; }

# 1. Baseline of REV: rows-branch-*.jsonl, summary-branch.json, profile-branch.json.
#    About 48 min; 294 measured processes and 60 profiled ones.
$PY $D --checkout . --revision "$REV" --output "$OUT/branch" \
  --condition 5:50:warm:3 --condition 5:0:warm:1 --condition 5:200:warm:1 \
  --condition 5:50:cold:1 --condition 1:50:warm:3 --condition 10:50:warm:1 \
  --no-metrics-repeats 3 --profile-concurrency 5 --profile-latency-ms 50
# rows-branch-c5.jsonl holds the rows of branch/rows.jsonl at concurrency 5,
# latency 50, warm (the profiled ones too) and rows-branch-rest.jsonl the
# others, both in that order.

# 2. Hardware counters with metrics on and off (counters.jsonl): c1, latency 0,
#    full-size state, three pairs per command after one warm-up pair. Step 3
#    ran during this step; instruction counts do not depend on that load,
#    cycles and CPU time do.
$PY "$SCRIPT_DIR/counters.py" --revision "$REV" --revision "$MAIN" \
  --commands status,merge-status,wait-worker,register,delegate,review-request \
  --repeats 3 --state-scale 1.0 --output "$OUT/counters.jsonl" --work "$OUT/counters"
$PY "$SCRIPT_DIR/counters.py" --revision "$BEFORE" \
  --commands status,merge-status,wait-worker \
  --repeats 3 --state-scale 1.0 --output "$OUT/counters.jsonl" --work "$OUT/counters"

# 3. Real host, read-only commands at REV (host-metrics.jsonl), three times each.
for i in 1 2 3; do
  for command in status merge-status; do
    PARENT_METRICS_FILE="$OUT/host-metrics.jsonl" \
      $PY .agents/ops/parent/__main__.py --repo Motoki0705/tennis-lab --parent 2903 "$command" > /dev/null
  done
done

# 4. Metrics on/off, pass a (rows-overhead-aN.jsonl = overhead-aN/rows.jsonl):
#    REV and main alternately, twice, c1 latency 0.
i=0
for rev in "$REV" "$MAIN" "$REV" "$MAIN"; do
  i=$((i + 1))
  $PY $D --checkout . --revision "$rev" --output "$OUT/overhead-a$i" \
    --commands status,merge-status,wait-worker --no-metrics-repeats 5 \
    --condition 1:0:warm:0
done

# 5. main with the same driver (rows-main.jsonl = main/rows.jsonl, summary-main.json).
$PY $D --checkout . --revision "$MAIN" --output "$OUT/main" \
  --condition 1:50:warm:3 --condition 5:50:warm:3 --condition 10:50:warm:1

# 6. Metrics on/off, pass b (rows-overhead-bN.jsonl): the reviewed head, the
#    head before the frame-stack fix, REV and main alternately, twice; then the
#    counters of the reviewed head (appended to counters.jsonl).
i=0
for rev in "$REVIEWED" "$BEFORE" "$REV" "$MAIN" "$REVIEWED" "$BEFORE" "$REV" "$MAIN"; do
  i=$((i + 1))
  $PY $D --checkout . --revision "$rev" --output "$OUT/overhead-b$i" \
    --commands status,merge-status,wait-worker --no-metrics-repeats 5 \
    --condition 1:0:warm:0
done
$PY "$SCRIPT_DIR/counters.py" --revision "$REVIEWED" \
  --commands status,merge-status,wait-worker \
  --repeats 3 --state-scale 1.0 --output "$OUT/counters.jsonl" --work "$OUT/counters"

# 7. Registry primitives (primitives.jsonl). These were measured on the seed of
#    the first baseline of 2026-11-30 (de541b2b6); the seed of step 1 has the
#    same 68 records and largest record, 2.7 KB less in total.
PARENTS="$OUT/branch/seed/base/state/tennis-lab-agents/parent-sessions/parents"
$PY "$SCRIPT_DIR/py_primitives.py" "$PARENTS"
# The Rust side (serde =1.0.228, serde_json =1.0.149, release build) is in the
# result comment of issue #2931: cargo build --release --offline, then run the
# binary with "$PARENTS".

# Recompute a summary with  $PY $D --summarize <rows files>  and print it with
# $PY $D --report <summary>. Every table of the node comes from the saved files:
$PY "$SCRIPT_DIR/tables.py" "$SCRIPT_DIR"
