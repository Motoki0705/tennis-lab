#!/usr/bin/env bash
# Run from the implementation checkout. Environment URLs are local read scopes.
set -euo pipefail
: "${DATA_ROOT:?}" "${OUT:?}" "${AUDIT_MODE:?}" "${DATABASE_URL:?}" "${TARGET_MATCH:?}"
export PYTHONHASHSEED=0 CUDA_VISIBLE_DEVICES=''
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
manifest=24d1c297f9a5e37a9eee461264036a31f0029fc4b1dbbc68bc3993c6a401c955
terminal_gt=897388b61f9dfcf609222979d429e2a6bf63e7973543ce8631ccbeab5723c654
hitter=knowledge/runs/run-i3276-meiji-v6-analytics/hitter-reference-v6.csv
hitter_pin=6d43d84a77379d11b8d890b3ea310c12a0163dd0c035fc6e931a56345891acd2
release="$DATA_ROOT/tennis_multiview/processed/meiji_4cam/benchmarks/multiview-v6"
mkdir -p "$OUT"
git rev-parse HEAD > "$OUT/$AUDIT_MODE-head"
reference=()
if [[ -n ${GT_MATCH:-} ]]; then reference=(--reference-match-context "$GT_MATCH"); fi
scenes=()
if [[ ${AUDIT_SUMMARY_ONLY:-0} != 1 ]]; then scenes=(--scenes-output "$OUT/$AUDIT_MODE-scenes.json"); fi
/usr/bin/time -f '%e' -o "$OUT/$AUDIT_MODE.seconds" \
  .venv/bin/python -m src.tennis_scene.analytics facts audit --match-context "$TARGET_MATCH" --owner-team "${OWNER:-1}" \
    "${reference[@]}" --benchmark "$release" --manifest-sha256 "$manifest" --data-root "$DATA_ROOT" \
    --terminal-gt-sha256 "$terminal_gt" --hitter-reference "$hitter" --hitter-reference-sha256 "$hitter_pin" \
    "${scenes[@]}" > "$OUT/$AUDIT_MODE-audit.json"
jq -e '.clips_by_split == {train:47,val:11,test:11} and .scored_splits == ["train","val"]
  and ([.groups[] | select(.split=="test") | has("confirmed_correct") or has("held_prediction_correct")] | any | not)' \
  "$OUT/$AUDIT_MODE-audit.json" >/dev/null
sha256sum "$OUT/$AUDIT_MODE-audit.json"
if [[ ${#scenes[@]} -gt 0 ]]; then sha256sum "$OUT/$AUDIT_MODE-scenes.json"; fi
