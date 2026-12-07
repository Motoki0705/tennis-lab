#!/usr/bin/env bash
set -euo pipefail
# Run from the pinned implementation checkout. Set the URLs of the fresh DB copies.
: "${OUT:?}" "${DATA_ROOT:?}" "${PG_CONTAINER:?}" "${REVIEWED_COPY_URL:?}" "${COMPARISON_COPY_URL:?}"
: "${BASELINE_AUDIT:?}"
root=$PWD
SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
implementation_head=bc2f9a963cbc9d4105fd1b72c1d0849660a25f39
ledger_head=4057ef0cd8d23c021d67a302e4cf71e52fe953c2
OUT=$(realpath --canonicalize-missing "$OUT")
results="$OUT/capture"
mkdir -p "$results"
test "$(git rev-parse HEAD)" = "$implementation_head"
git rev-parse HEAD > "$results/head"
export CUDA_VISIBLE_DEVICES='' PYTHONHASHSEED=0
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONPATH="$root${PYTHONPATH:+:$PYTHONPATH}"
compat=$(mktemp -d "$OUT/compat.XXXXXX")
compat_tree=$(git merge-tree --write-tree "$implementation_head" "$ledger_head")
test "$compat_tree" = 5b9c45829c40dab9a9b62150ee3d9174f3f33c2a
printf '%s\n' "$compat_tree" > "$results/compat-tree"
git archive "$compat_tree" src | tar -x -C "$compat"
reviewed_url="$REVIEWED_COPY_URL"
comparison_url="$COMPARISON_COPY_URL"
test "$PG_CONTAINER" != tennis-lab-3714-v6
test "$PG_CONTAINER" != tennis-lab-3714-audit-v6
test "$(docker inspect --format '{{index .Config.Labels "org.tennis-lab.tennis-web.v6-owner"}}' "$PG_CONTAINER")" = parent-3714
cluster=$(docker exec -u postgres "$PG_CONTAINER" psql -X -Atqc 'SELECT system_identifier FROM pg_control_system()')
for url in "$reviewed_url" "$comparison_url"; do
    copy_cluster=$(DATABASE_URL="$url" .venv/bin/python - <<'PIN'
from src.tennis_scene.analytics.db.connection import analytics_engine

with analytics_engine().connect() as connection:
    print(connection.exec_driver_sql("SELECT system_identifier FROM pg_control_system()").scalar_one())
PIN
)
    test "$cluster" = "$copy_cluster"
done
release_parent="$DATA_ROOT/tennis_multiview/processed/meiji_4cam/benchmarks"
manifest=24d1c297f9a5e37a9eee461264036a31f0029fc4b1dbbc68bc3993c6a401c955
links=1c4ec231365bc6b39f23f4f884ec1c6c715449bfd3f04c2ef762647a23e35d10
release="$release_parent/multiview-v6"
identity_dir="$release_parent/multiview-v6-identity/$manifest/match_default"
terminal_gt=897388b61f9dfcf609222979d429e2a6bf63e7973543ce8631ccbeab5723c654
hitter="$root/knowledge/runs/run-i3276-meiji-v6-analytics/hitter-reference-v6.csv"
hitter_pin=6d43d84a77379d11b8d890b3ea310c12a0163dd0c035fc6e931a56345891acd2
settings="$root/knowledge/runs/run-i2935-v5-analytics-modes/match-settings.json"
printf '%s  %s\n' 278a0d9b7af3de4c5ea09272decfa12239a34cd4d4419390e2e3e951a1e56f79 "$settings" | sha256sum --check --status
py=("$root/.venv/bin/python")
cli=(
    "${py[@]}"
    -m src.tennis_scene.analytics
)
truth=(--terminal-gt-sha256 "$terminal_gt" --terminal-gt-sources human_reviewed,human_corrected --terminal-gt-min-confidence high)
inputs=(--owner-team 1 --manifest-sha256 "$manifest")
link_args=(--auto-identity-dir "$identity_dir" --identity-links-sha256 "$links")

timed() {
    local name=$1
    shift
    /usr/bin/time -f '%e' -o "$results/$name.seconds" "$@" > "$results/$name.json"
}

capture() {
    local mode=$1 match=$2 stage=$3
    local policy="$root/knowledge/runs/run-i3737-meiji-v6-fact-hold-policy/$mode-policy.json"
    if [[ $mode == auto && $stage == after ]]; then
        policy="$results/compat/auto-policy-after.json"
    fi
    echo "Capture $mode/$stage ($match)"
    "${py[@]}" "$SCRIPT_DIR/capture.py" "$mode" "$match" "$results/$mode/$stage"
    if [[ $stage == before ]]; then
        jq -e '[.team_pair_assignments[].assignment_version] | unique == ["s3_court_pairs.v1"]' \
            "$results/$mode/$stage/tables.json" >/dev/null
    fi
    (
        cd "$compat"
        export PYTHONPATH="$compat:$PYTHONPATH"
        "${py[@]}" "$SCRIPT_DIR/capture.py" "$mode" "$match" "$results/compat/$mode/$stage" --ledger-policy "$policy"
    )
}

audit() {
    local mode=$1 match=$2 variant=${3:-main}
    local name="$mode-audit-after"
    (
        export PGOPTIONS='-c default_transaction_read_only=on'
        if [[ $variant == compat ]]; then
            cd "$compat"
            export PYTHONPATH="$compat:$PYTHONPATH"
            name="compat/$name"
        fi
        timed "$name" "${cli[@]}" facts audit --match-context "$match" --reference-match-context 2 \
            --benchmark "$release" --data-root "$DATA_ROOT" "${inputs[@]}" "${truth[@]}" \
            --hitter-reference "$hitter" --hitter-reference-sha256 "$hitter_pin"
    )
    if [[ $variant == compat ]]; then name="compat/$name"; fi
    jq -e '.scored_splits == ["train","val"] and
        ([.groups[] | select(.split=="test") | has("confirmed_correct") or has("held_prediction_correct")] | any | not)' \
        "$results/$name.json" >/dev/null
}

export DATABASE_URL="$comparison_url"
"${py[@]}" "$SCRIPT_DIR/capture.py" gt 2 "$results/gt"
capture auto 1 before
export DATABASE_URL="$reviewed_url" FACTS_REFERENCE_DATABASE_URL="$comparison_url"
capture reviewed_sequence 1 before

echo 'Refresh S3 for reviewed_sequence'
timed reviewed-identity "${cli[@]}" identity --benchmark "$release" "${inputs[@]}" --ingest-run 1 "${link_args[@]}"
timed reviewed-positioning "${cli[@]}" positioning --benchmark "$release" "${inputs[@]}" --match-context 1 "${truth[@]}"
capture reviewed_sequence 1 after
audit reviewed_sequence 1

export DATABASE_URL="$comparison_url"
unset FACTS_REFERENCE_DATABASE_URL
echo 'Reingest Auto with the new S3 assignment version'
timed auto-ingest "${cli[@]}" ingest --mode auto --release-root "$release" --clip-boundaries oracle \
    --match-settings "$settings" "${inputs[@]}" "${link_args[@]}"
auto_match=$(jq -er '.match_context_id | select(. > 2)' "$results/auto-ingest.json")
audit auto "$auto_match"
audit auto "$auto_match" compat
(
    cd "$compat"
    export PYTHONPATH="$compat:$PYTHONPATH"
    "${cli[@]}" facts policy derive --audit "$results/compat/auto-audit-after.json" \
        --output "$results/compat/auto-policy-after.json" \
        --relax-min-accuracy 0.90 --reject-below-accuracy 0.70 --min-comparisons 10
)
capture auto "$auto_match" after
test "$(git rev-parse HEAD)" = "$implementation_head"
"${py[@]}" "$SCRIPT_DIR/compare.py" "$results" "$BASELINE_AUDIT" "$OUT/tables"
