#!/usr/bin/env bash
set -euo pipefail

# Invoke from the implementation checkout to use its CLI and pinned dependencies.
if [[ $# != 4 ]]; then
  echo "Usage: bash repro.sh DATA_ROOT TRACKING_ROOT OUTPUT_DIR OWNER_TEAM_ID" >&2
  exit 2
fi

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
data_root=$1
tracking_root=$2
out=$3
owner=$4
meiji="$data_root/tennis_multiview/processed/meiji_4cam"
release="$meiji/benchmarks/multiview-v5"
manifest=50851e22503254c75f3cff9d60450c4c21f03f26c9bb51e9e82f2259d0c830e7
projects=950cf57ec383aec1899898c01b43f3fb549732c1becc0383441d24f7a73a94d0
terminal_gt=6e95776e4fb5aefbc3faa105898d2a65d32497842e59e87beb099c15d8abca02
serve_observations=95e39faefa2e6b18fde183207805982e4cede751216139303ddc4848dbb177b1
expected_links=960d652cb89fb554460bf7c252a47a4f9ba894b6d0a2b00e9e66b52b3d1ab5c8
analytics() {
  .venv/bin/python -m src.tennis_scene.analytics "$@"
}

mkdir -p -- "$out"
mkdir -- "$out/gt" "$out/auto"
analytics db upgrade
analytics db check
PYTHONPATH=. .venv/bin/python "$SCRIPT_DIR/derive_links.py" "$release" "$manifest" "$tracking_root" "$out/auto-link" > "$out/auto/links-sha256.txt"
links=$(cat "$out/auto/links-sha256.txt")
[[ "$links" == "$expected_links" ]]

analytics ingest --mode auto --release-root "$release" --manifest-sha256 "$manifest" \
  --clip-boundaries oracle --match-settings "$SCRIPT_DIR/match-settings.json" \
  --auto-identity-dir "$out/auto-link" --identity-links-sha256 "$links" \
  --owner-team "$owner" > "$out/auto/ingest.json"
match=$(jq -r .match_context_id "$out/auto/ingest.json")
analytics metrics generate --mode auto --owner-team "$owner" --match-context "$match" \
  --manifest-sha256 "$manifest" --identity-manifest-sha256 "$manifest" > "$out/auto/metrics.json"
analytics export --match-context "$match" --owner-team "$owner" > "$out/auto/scope.json"

analytics ingest --mode gt --release-root "$release" --manifest-sha256 "$manifest" \
  --data-root "$data_root" --projects "$meiji/projects.json" --projects-sha256 "$projects" \
  --owner-team "$owner" > "$out/gt/ingest.json"
run=$(jq -r .ingest_run_id "$out/gt/ingest.json")
match=$(jq -r .match_context_id "$out/gt/ingest.json")
for stage in hitter geometry identity; do
  analytics "$stage" --benchmark "$release" --manifest-sha256 "$manifest" \
    --ingest-run "$run" --owner-team "$owner" > "$out/gt/$stage.json"
done
gt_match=(--mode gt --owner-team "$owner" --match-context "$match"
  --manifest-sha256 "$manifest" --identity-manifest-sha256 "$manifest")
analytics metrics generate "${gt_match[@]}" > "$out/gt/metrics-without-outcome-gt.json"
analytics outcome-gt store --terminal-gt "$meiji/point_outcome_gt/terminal_cause_gt.v1.json" \
  --terminal-gt-sha256 "$terminal_gt" \
  --serve-observations "$meiji/point_outcome_gt/observations_v1/serves.tsv" \
  --serve-observations-sha256 "$serve_observations" \
  --benchmark "$release" --manifest-sha256 "$manifest" \
  --ingest-run "$run" --owner-team "$owner" > "$out/gt/outcome-gt.json"
analytics metrics generate "${gt_match[@]}" --terminal-gt-sha256 "$terminal_gt" \
  --terminal-gt-sources ai_draft,human_reviewed,human_corrected \
  --terminal-gt-min-confidence high > "$out/gt/metrics.json"
analytics export --match-context "$match" --owner-team "$owner" > "$out/gt/scope.json"

.venv/bin/python "$SCRIPT_DIR/summarize.py" "$out" > "$out/summary.json"
cat "$out/summary.json"
