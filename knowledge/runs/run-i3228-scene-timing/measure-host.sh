#!/usr/bin/env bash
# Keep all host timing and native profiles in a single local resource reservation.
set -eu
export CUDA_VISIBLE_DEVICES=''
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export PYTHONPATH=.

if [[ $# -lt 6 || $# -gt 7 || ${7:-host-only} != host-only ]]; then
    printf 'usage: %s I2363 V6_WORK I2444_CANDIDATES CPU_NODES_OUTPUT PY_SPY OUTPUT [host-only]\n' "$0" >&2
    exit 2
fi
i2363=$1
v6_work=$2
candidates=$3
cpu_nodes=$4
spy=$(realpath -- "$5")
output=$(realpath -m -- "$6")
output_root=$(realpath -- outputs)
case "$output" in
    "$output_root"/*) ;;
    *) printf 'Use a dedicated directory under worktree outputs\n' >&2; exit 2 ;;
esac
mkdir -- "$output"
bundle=knowledge/runs/run-i3228-scene-timing
python=.venv/bin/python
short_clip=video_000/clip_027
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

profile() {
    local name=$1 completion=$2
    shift 2
    "$spy" record --native --threads --full-filenames --rate 49 --format raw \
        --output "$output/$name.raw" -- "$@" || return
    [[ -s "$output/$name.raw" ]] && jq -e '
        .cuda_initialized == false or .cuda_initialized_at_end == false
    ' "$output/$completion" >/dev/null
}

printf 'phase\texit_code\twall_s\n' > "$output/stages.tsv"
"$spy" --version > "$output/py-spy-version.txt"
run_stage host "$python" -B "$bundle/host.py" --i2363 "$i2363" --v6-work "$v6_work" \
    --multiview "$cpu_nodes/multiview" --output "$output/host"
if [[ $# -eq 6 ]]; then
    run_stage persistence "$python" -B "$bundle/persist.py" --i2363 "$i2363" --output "$output/persistence"
    run_stage profile-standard profile standard profile-standard/done.json "$python" -B "$bundle/run.py" \
        --i2363 "$i2363" --v6-work "$v6_work" --clip "$short_clip" --output "$output/profile-standard" \
        --node court_detection --node person_tracking --node player_selection --node player_triangulation \
        --node body_placement --node scene_assembly standard
    run_stage profile-multiview profile multiview profile-multiview/done.json "$python" -B "$bundle/multiview.py" \
        --i2363 "$i2363" --v6-work "$v6_work" --candidates "$candidates" --clip "$short_clip" \
        --output "$output/profile-multiview"
    run_stage profile-publication profile publication profile-publication/timing.json "$python" -B "$bundle/persist.py" \
        --i2363 "$i2363" --clip "$short_clip" --output "$output/profile-publication"
fi
run_stage profile-host profile host profile-host/done.json "$python" -B "$bundle/host.py" --i2363 "$i2363" \
    --clip "$short_clip" --camera cam0 --output "$output/profile-host"
exit "$job_exit"
