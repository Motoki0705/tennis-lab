#!/usr/bin/env bash
set -euo pipefail
release=${RELEASE_ROOT:?}
manifest=${MANIFEST_SHA256:?}
meiji=${MEIJI_ROOT:?}
links=${LINKS_DIR:?}
links_pin=${LINKS_SHA256:?}
settings=${MATCH_SETTINGS:?}
settings_pin=${MATCH_SETTINGS_SHA256:?}
projects=${PROJECTS_SHA256:?}
terminal_gt=${TERMINAL_GT_SHA256:?}
serve_observations=${SERVE_OBSERVATIONS_SHA256:?}
out=${OUT:?}
owner=${OWNER:?}
analytics() { .venv/bin/python -m src.tennis_scene.analytics "$@"; }
timed() { /usr/bin/time -f '%e' -o "$1" .venv/bin/python -m src.tennis_scene.analytics "${@:2}"; }
case "${1:-}" in
  ''|--reuse-auto) ;;
  *) printf 'Usage: prepare.sh [--reuse-auto]\n' >&2; exit 2 ;;
esac
mkdir -p "$out"
printf '%s  %s\n' "$settings_pin" "$settings" | sha256sum --check --status
analytics db upgrade
analytics db check > "$out/db-check.json"
args=(--release-root "$release" --manifest-sha256 "$manifest" --owner-team "$owner")
identity_args=(--auto-identity-dir "$links" --identity-links-sha256 "$links_pin")
for boundaries in oracle observed; do
  name=auto
  if [[ $boundaries == observed ]]; then name=auto-observed; fi
  if [[ ${1:-} == --reuse-auto ]]; then
    jq -e '.match_context_id | numbers' "$out/$name-ingest.json" > /dev/null
  else
    timed "$out/$name-ingest.seconds" ingest --mode auto "${args[@]}" "${identity_args[@]}" \
      --clip-boundaries "$boundaries" --match-settings "$settings" > "$out/$name-ingest.json"
  fi
done
for mode in gt hybrid; do
  sidecars=()
  if [[ $mode == hybrid ]]; then sidecars=("${identity_args[@]}"); fi
  timed "$out/$mode-ingest.seconds" ingest --mode "$mode" "${args[@]}" "${sidecars[@]}" \
    --data-root "${DATA_ROOT:?}" --projects "$meiji/projects.json" --projects-sha256 "$projects" \
    > "$out/$mode-ingest.json"
  run=$(jq -er .ingest_run_id "$out/$mode-ingest.json")
  scope=(--benchmark "$release" --manifest-sha256 "$manifest" --ingest-run "$run" --owner-team "$owner")
  for stage in hitter geometry; do
    timed "$out/$mode-$stage.seconds" "$stage" "${scope[@]}" > "$out/$mode-$stage.json"
  done
  timed "$out/$mode-identity.seconds" identity "${scope[@]}" "${sidecars[@]}" > "$out/$mode-identity.json"
  timed "$out/$mode-outcome-gt.seconds" outcome-gt store "${scope[@]}" \
    --terminal-gt "$meiji/point_outcome_gt/terminal_cause_gt.v1.json" --terminal-gt-sha256 "$terminal_gt" \
    --serve-observations "$meiji/point_outcome_gt/observations_v1/serves.tsv" \
    --serve-observations-sha256 "$serve_observations" > "$out/$mode-outcome-gt.json"
done
