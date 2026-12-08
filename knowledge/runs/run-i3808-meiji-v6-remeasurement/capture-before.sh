#!/usr/bin/env bash
set -euo pipefail
: "${BEFORE:?Directory for the fixed comparison inputs}" "${DATA_ROOT:?Meiji input root}"
: "${BASE_POLICY_DIR:?Fixed #3737 output}" "${BASE_READINGS_DIR:?Fixed #3752 output}"
: "${DATABASE_URL_REVIEWED_V6:?Read-only reviewed V6 database}"
: "${DATABASE_URL_AUTO_V6:?Read-only Auto and reference V6 database}"
export PGOPTIONS='-c default_transaction_read_only=on'
export PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=''
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1

mkdir "$BEFORE"
before=$(realpath "$BEFORE")
root="$PWD"
review_configs=(reviewed_sequence annotated_sequence)
for mode in "${review_configs[@]}" auto; do
    mkdir "$before/$mode"
    if [[ $mode == auto || $mode == reviewed_sequence ]]; then
        for kind in audit facts scenes policy strict teacher practical comparison; do
            ln -s "$(realpath "$BASE_POLICY_DIR/$mode-$kind.json")" "$before/$mode/$kind.json"
        done
    else
        for kind in audit facts policy strict teacher practical; do
            ln -s "$(realpath "$BASE_READINGS_DIR/audit/$mode-$kind.json")" "$before/$mode/$kind.json"
        done
    fi
    ln -s "$(realpath "$BASE_READINGS_DIR/after/$mode-statistics.json")" "$before/$mode/statistics.json"
done

py="$root/.venv/bin/python"
for mode in reviewed_sequence auto truth; do
    database="$DATABASE_URL_AUTO_V6"
    match=1
    if [[ $mode == reviewed_sequence ]]; then
        database="$DATABASE_URL_REVIEWED_V6"
    elif [[ $mode == truth ]]; then
        match=2
    fi
    dir="$before/$mode"
    DATABASE_URL="$database" "$py" -m src.tasks.event_vlm.db_qa snapshot \
        --match-context "$match" --owner-team 1 --output "$dir/snapshot.json" > "$dir-snapshot.json"
done
ln -s ../reviewed_sequence/snapshot.json "$before/annotated_sequence/snapshot.json"

baseline_src="$(mktemp -d "$before/source.XXXXXXXX")"
git archive 80da7a4cf20ecd34fc964fc6d2273fca6cf3566c src | tar -x -C "$baseline_src"
gt=897388b61f9dfcf609222979d429e2a6bf63e7973543ce8631ccbeab5723c654
manifest=24d1c297f9a5e37a9eee461264036a31f0029fc4b1dbbc68bc3993c6a401c955
release="$DATA_ROOT/tennis_multiview/processed/meiji_4cam/benchmarks/multiview-v6"
hitter="$root/knowledge/runs/run-i3276-meiji-v6-analytics/hitter-reference-v6.csv"
annotated="$before/annotated_sequence"
(
    cd "$baseline_src"
    export PYTHONPATH="$baseline_src${PYTHONPATH:+:$PYTHONPATH}"
    DATABASE_URL="$DATABASE_URL_REVIEWED_V6" FACTS_REFERENCE_DATABASE_URL="$DATABASE_URL_AUTO_V6" \
        "$py" -m src.tennis_scene.analytics facts audit --statistics-mode annotated_sequence \
        --match-context 1 --owner-team 1 --reference-match-context 2 --benchmark "$release" \
        --manifest-sha256 "$manifest" --data-root "$DATA_ROOT" --terminal-gt-sha256 "$gt" \
        --hitter-reference "$hitter" --hitter-reference-sha256 6d43d84a77379d11b8d890b3ea310c12a0163dd0c035fc6e931a56345891acd2 \
        --policy "$annotated/policy.json" --comparison-output "$annotated/comparison.json" \
        --scenes-output "$annotated/scenes.json" > "$annotated/audit-with-policy.json"
)
for mode in annotated_sequence auto; do
    dir="$before/$mode"
    "$py" -m src.tasks.event_vlm.db_qa generate --snapshot "$dir/snapshot.json" \
        --snapshot-sha256 "$(sha256sum "$dir/snapshot.json" | cut -d ' ' -f 1)" \
        --policy "$dir/policy.json" --output "$dir/qa" > "$dir/qa-generation.json"
done
