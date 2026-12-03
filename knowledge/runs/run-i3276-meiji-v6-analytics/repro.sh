#!/usr/bin/env bash
# Run from the repository root against dedicated PostgreSQL 17 databases.
set -euo pipefail
SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
action=${1:?usage: repro.sh v5|v6|demo}
shift
: "${DATABASE_URL:?}" "${OUT:?}" "${OWNER:?}"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONHASHSEED=0 CUDA_VISIBLE_DEVICES=''
source "$SCRIPT_DIR/../run-i2939-meiji-analytics-comparison/v5-pins.sh"
v5_root=$RELEASE_ROOT
v5_manifest=$MANIFEST_SHA256
v5_sums=d9a1d0ce37955b811ee4550d9f4839bd0007ae891faba60a6653df98a8fa6e0b

mkdir -p "$OUT"
git rev-parse HEAD > "$OUT/implementation-head"
check_pin() { printf '%s  %s\n' "$1" "$2" | sha256sum --check; }
timed() {
  local name=$1
  shift
  /usr/bin/time -f '%e' -o "$OUT/$name.seconds" .venv/bin/python -m src.tennis_scene.analytics "$@" > "$OUT/$name.json"
}

if [[ $action == v5 ]]; then
  export LINKS_DIR="${V5_LINKS_DIR:?}"
  check_pin "$v5_sums" "$RELEASE_ROOT/SHA256SUMS"
  exec bash "$SCRIPT_DIR/../run-i2939-meiji-analytics-comparison/repro.sh" "$@"
fi

export RELEASE_ROOT="$MEIJI_ROOT/benchmarks/multiview-v6"
export MANIFEST_SHA256=24d1c297f9a5e37a9eee461264036a31f0029fc4b1dbbc68bc3993c6a401c955
export LINKS_SHA256=1c4ec231365bc6b39f23f4f884ec1c6c715449bfd3f04c2ef762647a23e35d10
export LINKS_DIR="$MEIJI_ROOT/benchmarks/multiview-v6-identity/$MANIFEST_SHA256/match_default"
check_pin "$MANIFEST_SHA256" "$RELEASE_ROOT/manifest.json"
check_pin f6cd65e6b93c5883110ea49272ccc8c928c165860aa155f2427c4e702b0a46a4 "$RELEASE_ROOT/SHA256SUMS"

case "$action" in
  v6)
    check_pin "$v5_sums" "$v5_root/SHA256SUMS"
    check_pin "$LINKS_SHA256" "$LINKS_DIR/player_identity_links.json"
    /usr/bin/time -f '%e' -o "$OUT/v6-input-audit.seconds" .venv/bin/python "$SCRIPT_DIR/v6_inputs.py" \
      --v5-root "$v5_root" --v5-sha "$v5_manifest" --v6-root "$RELEASE_ROOT" --v6-sha "$MANIFEST_SHA256" \
      --hitter-reference "$HITTER_REFERENCE" --hitter-sha "$HITTER_REFERENCE_SHA256" --out "$OUT"
    export HITTER_REFERENCE="$OUT/hitter-reference-v6.csv"
    export HITTER_REFERENCE_SHA256
    HITTER_REFERENCE_SHA256=$(jq -er .v6_hitter_reference_sha256 "$OUT/v6-input-audit.json")
    /usr/bin/time -f '%e' -o "$OUT/comparison.seconds" bash "$SCRIPT_DIR/../run-i2939-meiji-analytics-comparison/repro.sh" "$@"
    (cd "$OUT" && sha256sum comparison.json hitter-reference-v6.csv v6-input-audit.json > SHA256SUMS)
    ;;
  demo)
    [[ $# == 0 ]]
    : "${VERSION_DIR:?}" "${PG_CONTAINER:?}" "${PGDATABASE:?}" "${RESTORE_DB:?}" "${PGUSER:?}"
    psql() { docker exec -i "$PG_CONTAINER" psql -X -v ON_ERROR_STOP=1 -U "$PGUSER" -d "$PGDATABASE" "$@"; }
    [[ $(psql -Atc 'SELECT count(*) FROM public.ingest_runs') == 0 ]]
    timed ingest ingest --mode gt --release-root "$RELEASE_ROOT" --manifest-sha256 "$MANIFEST_SHA256" \
      --owner-team "$OWNER" --data-root "$DATA_ROOT" --projects "$MEIJI_ROOT/projects.json" --projects-sha256 "$PROJECTS_SHA256"
    scope=(--benchmark "$RELEASE_ROOT" --manifest-sha256 "$MANIFEST_SHA256" --owner-team "$OWNER"
      --ingest-run "$(jq -er .ingest_run_id "$OUT/ingest.json")")
    for stage in hitter geometry identity; do
      timed "$stage" "$stage" "${scope[@]}"
    done
    timed outcome-gt outcome-gt store "${scope[@]}" \
      --terminal-gt "$MEIJI_ROOT/point_outcome_gt/terminal_cause_gt.v1.json" --terminal-gt-sha256 "$TERMINAL_GT_SHA256" \
      --serve-observations "$MEIJI_ROOT/point_outcome_gt/observations_v1/serves.tsv" --serve-observations-sha256 "$SERVE_OBSERVATIONS_SHA256"
    metrics=(metrics generate --mode gt --owner-team "$OWNER" --match-context "$(jq -er .match_context_id "$OUT/ingest.json")"
      --manifest-sha256 "$MANIFEST_SHA256" --identity-manifest-sha256 "$MANIFEST_SHA256"
      --terminal-gt-sha256 "$TERMINAL_GT_SHA256" --terminal-gt-sources ai_draft,human_reviewed,human_corrected)
    maximum=(--terminal-gt-min-confidence low --terminal-gt-reference-below-high)
    timed high "${metrics[@]}" --terminal-gt-min-confidence high
    timed max "${metrics[@]}" "${maximum[@]}"
    timed geometry-max "${metrics[@]}" "${maximum[@]}" --geometry-line-call-reference
    jq -e '.clip_count == 69 and .clips_by_split == {train:47,val:11,test:11} and
      .input_policy.mode == "gt" and .input_policy.sources.player_id == ["annotation"] and
      .input_policy.geometry_line_call_reference and ([.metric_snapshots[].metric_id] | unique | length == 32)' \
      "$OUT/geometry-max.json" > /dev/null
    mkdir -p "$VERSION_DIR"
    jq -e .geometry_line_call_comparison "$OUT/geometry-max.json" > "$VERSION_DIR/geometry-line-call-comparison.json"
    bash "$SCRIPT_DIR/../run-i3002-meiji-gt-demo-db/dump_and_verify.sh"
    ;;
  *) printf 'Usage: repro.sh v5|v6|demo\n' >&2; exit 2 ;;
esac
