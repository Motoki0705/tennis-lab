#!/usr/bin/env bash
set -euo pipefail
candidate=$1
evaluation=$2
run=$3
main=/home/kamimura/projects/tennis-lab
benchmark="$main/data/tennis_multiview/processed/meiji_4cam/benchmarks/multiview-v6"
models="$main/ckpt/body_models"
manifest="$evaluation/knowledge/runs/run-i2743-player-motion-d0/evaluation-manifest.json"
frozen_reference="$evaluation/src/tennis_scene/evaluation/body_placement/validation_reference_sha256.json"
evaluation_commit=9bdf7f649946b5942475cb6eb52db7cb39ac7c28
candidate_commit=dded860a3caec44aceab5609a3c1347e408f3de3
module=src.tennis_scene.evaluation.body_placement
common=(--split val --benchmark "$benchmark" --evaluation-manifest "$manifest")
python_cmd=(env -u PYTHONPATH .venv/bin/python)
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2

check_checkout() {
    local checkout=$1 expected_commit=$2 expected_ref=$3 actual_commit dirty actual_ref
    actual_commit=$(git -C "$checkout" rev-parse HEAD)
    dirty=$(git -C "$checkout" status --porcelain=v1 --untracked-files=all --ignore-submodules=none)
    if ! actual_ref=$(git -C "$checkout" symbolic-ref --quiet --short HEAD); then
        actual_ref=detached
    fi
    if [[ $actual_commit != "$expected_commit" || $actual_ref != "$expected_ref" || -n $dirty ]]; then
        printf 'Unexpected checkout %s (%s %s)\n%s\n' "$checkout" "$actual_ref" "$actual_commit" "$dirty" >&2
        return 1
    fi
    printf '%s %s %s clean\n' "$checkout" "$actual_commit" "$actual_ref"
}

timed() (
    local stage=$1 checkout=$2
    shift 2
    cd "$checkout"
    {
        printf 'cd %q &&' "$checkout"
        printf ' %q' "$@"
        printf '\n'
    } | tee -a "$run/commands.log"
    /usr/bin/time -f 'elapsed_s=%e exit=%x max_rss_kib=%M' -o "$run/$stage.time" "$@"
)

for name in reference baseline candidate control report.json; do
    if [[ -e "$run/$name" ]]; then
        printf 'Bundle or report path already exists: %s\n' "$run/$name" >&2
        exit 1
    fi
done
printf '%s\n' 'export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2' | tee "$run/commands.log"
check_checkout "$evaluation" "$evaluation_commit" detached | tee "$run/checkouts.log"
check_checkout "$candidate" "$candidate_commit" codex/parent-3277-issue-3308-e015 | tee -a "$run/checkouts.log"
printf '%s  %s\n' \
    24d1c297f9a5e37a9eee461264036a31f0029fc4b1dbbc68bc3993c6a401c955 "$benchmark/manifest.json" \
    6cd26882b242cdce2a3473e3261e6b52736b0e0083f530c6a9a7aa42cb4a2609 "$manifest" \
    a17461009b424909c44503290be2ab3a3380e3225d336f600d1339c82e121d01 "$frozen_reference" \
    | sha256sum --check - | tee "$run/input-pin-checks.log"
sha256sum "$benchmark/manifest.json" "$manifest" "$frozen_reference" \
    "$run/G90F45.json" "$run/refit-disabled.json" "$run/reproduce.sh" \
    "$models/smplx/SMPLX_NEUTRAL.npz" \
    "$models/gvhmr/smpl_mean_params.npz" \
    "$models/gvhmr/smplx2smpl_sparse.pt" \
    "$models/gvhmr/smpl_coco17_J_regressor.pt" \
    "$models/gvhmr/smplx_verts437.pt" \
    "$models/gvhmr/smpl_neutral_J_regressor.pt" > "$run/inputs.sha256"

timed reference "$evaluation" "${python_cmd[@]}" -m "$module" reference \
    "${common[@]}" --output "$run/reference"
timed baseline "$evaluation" "${python_cmd[@]}" -m "$module" replay \
    "${common[@]}" --body-models "$models" --output "$run/baseline"
timed candidate "$candidate" "${python_cmd[@]}" -m "$module" replay \
    "${common[@]}" --body-models "$models" --placement-overrides "$run/G90F45.json" --output "$run/candidate"
timed control "$candidate" "${python_cmd[@]}" -m "$module" replay \
    "${common[@]}" --body-models "$models" --placement-overrides "$run/refit-disabled.json" --output "$run/control"
timed score "$evaluation" "${python_cmd[@]}" -m "$module" score \
    "${common[@]}" --reference "$run/reference" --baseline "$run/baseline" \
    --candidate "$run/candidate" --output "$run/report.json"
(
    cd "$run"
    find reference baseline candidate control -type f -print0 | LC_ALL=C sort -z | xargs -0 sha256sum
    sha256sum report.json
) > "$run/replay-outputs.sha256"
timed pytest "$candidate" "${python_cmd[@]}" -m pytest \
    -n 0 -q -p no:cacheprovider --durations=5 \
    tests/unit/tennis_scene/motion_alignment \
    tests/unit/tennis_scene/pipeline/components/body/test_gvhmr_refit.py \
    tests/unit/tennis_scene/pipeline/test_trace_player_placement.py \
    tests/unit/tennis_scene/test_pipeline_configuration.py \
    tests/unit/tennis_scene/evaluation/body_placement 2>&1 | tee "$run/pytest.log"
check_checkout "$evaluation" "$evaluation_commit" detached | tee -a "$run/checkouts.log"
check_checkout "$candidate" "$candidate_commit" codex/parent-3277-issue-3308-e015 | tee -a "$run/checkouts.log"
