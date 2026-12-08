#!/usr/bin/env bash
set -euo pipefail

: "${OUT:?New directory for generated comparison artifacts}"
: "${DATA_ROOT:?Root of the fixed V6 data}"
: "${DATABASE_URL_REVIEWED_V6:?Read-only URL for reviewed and annotated V6}"
: "${DATABASE_URL_AUTO_V6:?Read-only URL for the Auto V6 scope}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
mapfile -t pins < <(.venv/bin/python - "$SCRIPT_DIR/receipts.json" <<'PY'
import json
import sys
from pathlib import Path

receipt = json.loads(Path(sys.argv[1]).read_bytes())
for field in ("implementation_head", "baseline_head", "manifest_sha256", "terminal_gt_v2_sha256", "hitter_reference_sha256"):
    print(receipt[field])
PY
)
test "$(git rev-parse HEAD)" = "${pins[0]}"
mkdir -p "$OUT"
baseline_source="$(mktemp -d "$OUT/baseline-source.XXXXXXXX")"
git archive "${pins[1]}" src | tar -x -C "$baseline_source"

export PGOPTIONS='-c default_transaction_read_only=on'
export PYTHONDONTWRITEBYTECODE=1
export CUDA_VISIBLE_DEVICES='' PYTHONHASHSEED=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
manifest="${pins[2]}"
terminal_gt="${pins[3]}"
hitter_pin="${pins[4]}"
hitter=knowledge/runs/run-i3276-meiji-v6-analytics/hitter-reference-v6.csv
release="$DATA_ROOT/tennis_multiview/processed/meiji_4cam/benchmarks/multiview-v6"
cli=(.venv/bin/python -m src.tennis_scene.analytics facts)
mkdir "$OUT/audit"
for mode in reviewed_sequence auto; do
    .venv/bin/python "$SCRIPT_DIR/check-frozen-audit.py" "$mode" > "$OUT/audit/$mode-frozen-preflight.json"
done
for mode in reviewed_sequence annotated_sequence auto; do
    export DATABASE_URL="$DATABASE_URL_REVIEWED_V6" FACTS_REFERENCE_DATABASE_URL="$DATABASE_URL_AUTO_V6"
    config=(--statistics-mode "$mode")
    if [[ $mode == auto ]]; then
        export DATABASE_URL="$DATABASE_URL_AUTO_V6"
        unset FACTS_REFERENCE_DATABASE_URL
        config=()
    fi
    scope=(--match-context 1 --owner-team 1 "${config[@]}" --terminal-gt-sha256 "$terminal_gt")
    stem="$OUT/audit/$mode"
    "${cli[@]}" audit "${scope[@]}" --reference-match-context 2 --benchmark "$release" \
        --manifest-sha256 "$manifest" --data-root "$DATA_ROOT" \
        --hitter-reference "$hitter" --hitter-reference-sha256 "$hitter_pin" > "$stem-audit.json"
    "${cli[@]}" policy derive --audit "$stem-audit.json" --output "$stem-policy.json"
    cmp "$SCRIPT_DIR/$mode-policy.json" "$stem-policy.json"
    "${cli[@]}" export "${scope[@]}" > "$stem-facts.json"
    for reading in strict teacher practical; do
        "${cli[@]}" read "${scope[@]}" --mode "$reading" --policy "$stem-policy.json" > "$stem-$reading.json"
    done

    env PYTHONPATH="$baseline_source:$PYTHONPATH" .venv/bin/python "$SCRIPT_DIR/measure.py" "$mode" "$OUT/before"
    .venv/bin/python "$SCRIPT_DIR/measure.py" "$mode" "$OUT/after" --fact-policy "$stem-policy.json" --baseline "$OUT/before/$mode-statistics.json"
done
.venv/bin/python "$SCRIPT_DIR/compare.py" "$OUT/before" "$OUT/after" "$OUT/comparison"
cmp "$SCRIPT_DIR/summary.json" "$OUT/comparison/summary.json"
cmp "$SCRIPT_DIR/disappeared-cells.csv" "$OUT/comparison/disappeared-cells.csv"
.venv/bin/python - "$SCRIPT_DIR/receipts.json" "$OUT" <<'PY'
import json
import sys
from hashlib import sha256
from pathlib import Path

receipt = json.loads(Path(sys.argv[1]).read_bytes())
out = Path(sys.argv[2])

def verify(path, digest):
    assert sha256(path.read_bytes()).hexdigest() == digest, path.name

for mode, run in receipt["modes"].items():
    audit = json.loads((out / "audit" / f"{mode}-audit.json").read_bytes())
    assert set(audit["scored_splits"]) == {"train", "val"}
    for name, digest in run["new_sha256"].items():
        verify(out / "audit" / f"{mode}-{name}.json", digest)
    for side, field in (("before", "old_sha256"), ("after", "current_statistics_sha256")):
        digest = run[field]["statistics"] if side == "before" else run[field]
        verify(out / side / f"{mode}-statistics.json", digest)
for name, digest in receipt["comparison_files_sha256"].items():
    verify(out / "comparison" / name, digest)
for mode, digest in receipt["frozen_preflight_sha256"].items():
    verify(out / "audit" / f"{mode}-frozen-preflight.json", digest)
strict = json.loads((out / "comparison" / "strict-diff.json").read_bytes())
assert all(mode["byte_equal"] for mode in strict.values())
total = sum(mode["after_cells"] for mode in strict.values())
print(f"{total:,} strict cells, three audits, two reservation preflights and practical comparisons match the recorded digests")
PY
