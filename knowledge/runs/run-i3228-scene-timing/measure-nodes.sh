#!/usr/bin/env bash
# Run the independent CPU trials in sequence so they do not contend with each other.
set -eu
export CUDA_VISIBLE_DEVICES=''
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export PYTHONPATH=.

if [[ $# -ne 5 ]]; then
    printf 'usage: %s I2363 V6_WORK I2444_CANDIDATES V5 OUTPUT\n' "$0" >&2
    exit 2
fi
i2363=$1
v6_work=$2
candidates=$3
v5=$4
output=$(realpath -m -- "$5")
output_root=$(realpath -- outputs)
case "$output" in
    "$output_root"/*) ;;
    *) printf 'Use a dedicated directory under worktree outputs\n' >&2; exit 2 ;;
esac
mkdir -- "$output"
bundle=knowledge/runs/run-i3228-scene-timing
python=.venv/bin/python

job_exit=0
run_stage() {
    local phase=$1 start exit_code=0
    shift
    start=$SECONDS
    printf '%s begins at %s\n' "$phase" "$(date --iso-8601=seconds)"
    "$@" || exit_code=$?
    printf '%s\t%d\t%d\n' "$phase" "$exit_code" "$((SECONDS-start))" >> "$output/stages.tsv"
    if (( exit_code != 0 )); then
        job_exit=1
    fi
}

measure_association() {
    local deadline=$((SECONDS+3600)) clip status=0 any_failure=0 remaining limit
    local selection
    selection=$(jq -r '.clips | keys[]' "$bundle/condition.json") || return
    mkdir -- "$output/association" || return
    local -a clip_ids
    mapfile -t clip_ids <<< "$selection"
    for clip in "${clip_ids[@]}"; do
        remaining=$((deadline-SECONDS))
        if (( remaining <= 0 )); then
            printf '%s\tbudget_exhausted\n' "$clip" >> "$output/association/attempts.tsv"
            any_failure=1
            continue
        fi
        limit=$remaining
        if (( limit > 1800 )); then limit=1800; fi
        status=0
        timeout --foreground --kill-after=10s "$limit" "$python" -B "$bundle/association.py" \
            --i2363 "$i2363" --output "$output/association/$clip" --clip "$clip" || status=$?
        printf '%s\t%d\t%d\n' "$clip" "$status" "$((3600+SECONDS-deadline))" >> "$output/association/attempts.tsv"
        if (( status != 0 )); then any_failure=1; fi
    done
    return "$any_failure"
}

printf 'phase\texit_code\twall_s\n' > "$output/stages.tsv"
run_stage association measure_association
run_stage standard "$python" -B "$bundle/run.py" \
    --i2363 "$i2363" --v6-work "$v6_work" --output "$output/standard" \
    --node court_detection --node court_calibration --node person_tracking --node player_selection \
    --node pose_estimation --node court_side --node camera_alignment --node player_triangulation \
    --node body_view_selection --node body_placement --node scene_assembly --node event_detection standard
run_stage multiview "$python" -B "$bundle/multiview.py" \
    --i2363 "$i2363" --v6-work "$v6_work" --candidates "$candidates" --output "$output/multiview"
run_stage identity "$python" -B "$bundle/identity.py" \
    --i2363 "$i2363" --v6-work "$v6_work" --v5 "$v5" --output "$output/identity"
exit "$job_exit"
