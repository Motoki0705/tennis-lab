#!/usr/bin/env bash
# Run from the implementation checkout with a dedicated PostgreSQL 17 database.
set -euo pipefail

export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONHASHSEED=0 CUDA_VISIBLE_DEVICES=''
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
: "${DATA_ROOT:?}" "${OWNER:?}" "${OUT:?}" "${DATABASE_URL:?}"
action=${1:?Choose build, statistics or legacy}
c14=knowledge/runs/run-i3276-meiji-v6-analytics
source knowledge/runs/run-i2939-meiji-analytics-comparison/v5-pins.sh
export RELEASE_ROOT="$MEIJI_ROOT/benchmarks/multiview-v6"
export MANIFEST_SHA256=24d1c297f9a5e37a9eee461264036a31f0029fc4b1dbbc68bc3993c6a401c955
export LINKS_SHA256=1c4ec231365bc6b39f23f4f884ec1c6c715449bfd3f04c2ef762647a23e35d10
export LINKS_DIR="$MEIJI_ROOT/benchmarks/multiview-v6-identity/$MANIFEST_SHA256/match_default"
mkdir -p "$OUT"
git rev-parse HEAD > "$OUT/implementation-head"

run() {
  local name=$1
  shift
  /usr/bin/time -f '%e' -o "$OUT/$name.seconds" .venv/bin/python -m src.tennis_scene.analytics "$@" > "$OUT/$name.json"
}

statistics() {
  run statistics metrics generate --mode annotated_sequence --owner-team "$OWNER" \
    --match-context "$(jq -er .match_context_id "$OUT/ingest.json")" \
    --manifest-sha256 "$MANIFEST_SHA256" --identity-manifest-sha256 "$MANIFEST_SHA256"
  jq -e '.clip_count == 69 and .clips_by_split == {train:47,val:11,test:11}
    and .mode == "annotated_sequence" and ([.metric_snapshots[].metric_id] | unique | length == 32)' \
    "$OUT/statistics.json" > /dev/null
}

case "$action" in
  build)
    : "${C16_PLAYER:?}"
    run upgrade db upgrade 0009
    run schema db check
    run ingest ingest --mode annotated_sequence --owner-team "$OWNER" \
      --release-root "$RELEASE_ROOT" --manifest-sha256 "$MANIFEST_SHA256" --clip-boundaries observed \
      --sequence-terminal-mode unconstrained --sequence-rules legacy \
      --sequence-identity match_default --sequence-player-observations "$C16_PLAYER" \
      --sequence-player-observations-sha256 1f2f92dcf814bd502f10b1f1673e48fd9d2d9e282fe02bfb2160837af66ceff4
    scope=(--owner-team "$OWNER" --benchmark "$RELEASE_ROOT" --manifest-sha256 "$MANIFEST_SHA256"
      --ingest-run "$(jq -er .ingest_run_id "$OUT/ingest.json")")
    run hitter hitter "${scope[@]}"
    run geometry geometry "${scope[@]}"
    run identity identity "${scope[@]}" --auto-identity-dir "$LINKS_DIR" --identity-links-sha256 "$LINKS_SHA256"
    statistics
    ;;
  statistics) statistics ;;
  legacy)
    : "${C14_CONTEXT_DIR:?}"
    for scope in gt hybrid auto auto-observed; do
      cp "$C14_CONTEXT_DIR/$scope-ingest.json" "$OUT/"
    done
    export HITTER_REFERENCE="$c14/hitter-reference-v6.csv"
    export HITTER_REFERENCE_SHA256=6d43d84a77379d11b8d890b3ea310c12a0163dd0c035fc6e931a56345891acd2
    run upgrade db upgrade 0009
    run schema db check
    /usr/bin/time -f '%e' -o "$OUT/comparison.seconds" \
      bash knowledge/runs/run-i2939-meiji-analytics-comparison/compare.sh > "$OUT/comparison.json"
    printf '%s  %s\n' 20c7045f719b19f195a9dff9be16b7c6b9868f6c6f0f6b325ff8e31f353404e1 \
      "$OUT/comparison.json" | sha256sum --check
    ;;
  *) printf 'Usage: repro.sh build|statistics|legacy\n' >&2; exit 2 ;;
esac
