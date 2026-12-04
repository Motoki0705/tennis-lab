#!/usr/bin/env bash
set -euo pipefail

export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1
candidate_tree=$(git rev-parse --show-toplevel)
main_checkout=$(dirname "$(git rev-parse --path-format=absolute --git-common-dir)")
baseline_tree="$candidate_tree-baseline"
evaluation_tree="$candidate_tree-evaluation"
baseline_commit=0bc1cec7d843ad0b8a50dd12adebf127dd4b0989
candidate_commit=fc8411715f2ed1eedbbe41b8f1ee80c234811732
evaluation_commit=9bdf7f649946b5942475cb6eb52db7cb39ac7c28
module=src.tennis_scene.evaluation.body_placement
script_dir=$(dirname "$(realpath -e "${BASH_SOURCE[0]}")")
out="$script_dir/validation-${candidate_commit:0:9}"
benchmark=$(realpath -e "$main_checkout/data/tennis_multiview/processed/meiji_4cam/benchmarks/multiview-v6")
models=$(realpath -e "$main_checkout/ckpt/body_models")
evaluation_manifest="$evaluation_tree/knowledge/runs/run-i2743-player-motion-d0/evaluation-manifest.json"
reference_pins="$evaluation_tree/src/tennis_scene/evaluation/body_placement/validation_reference_sha256.json"
e001=$(realpath -e "$main_checkout/.claude/worktrees/parent-3277-issue-3308-e001b/outputs/e001/run")

require_checkout() {
    local tree="$1" commit="$2"
    test "$(git -C "$tree" rev-parse HEAD)" = "$commit"
    test -z "$(git -C "$tree" status --porcelain=v1 --untracked-files=all --ignore-submodules=none)"
}

timed() {
    local name="$1" tree="$2"
    shift 2
    (
        cd "$tree"
        printf '%s ' "$name" "$tree"
        printf '%q ' "$@"
        printf '\n'
        /usr/bin/time -o "$out/time-$name.txt" -f 'wall_seconds=%e\ncpu_user_seconds=%U\ncpu_system_seconds=%S\npeak_rss_kib=%M\nexit=%x' "$@"
    )
}

require_checkout "$baseline_tree" "$baseline_commit"
require_checkout "$evaluation_tree" "$evaluation_commit"
require_checkout "$candidate_tree" "$candidate_commit"
git diff --exit-code "$evaluation_commit" "$baseline_commit" -- src
git diff --exit-code "$evaluation_commit" "$candidate_commit" -- src/tennis_scene/evaluation/body_placement
mkdir "$out"
printf '{"gvhmr_boundary_hold":true}\n' > "$out/placement-overrides.json"
printf '{"gvhmr_boundary_hold":false}\n' > "$out/disabled-overrides.json"
git diff --stat "$baseline_commit" "$candidate_commit" > "$out/diff-stat.txt"
git diff "$baseline_commit" "$candidate_commit" -- src > "$out/placement.patch"
sha256sum "$benchmark/manifest.json" "$evaluation_manifest" "$reference_pins" \
    "$models/smplx/SMPLX_NEUTRAL.npz" \
    "$models/gvhmr/"{smpl_mean_params.npz,smplx2smpl_sparse.pt,smpl_coco17_J_regressor.pt,smplx_verts437.pt,smpl_neutral_J_regressor.pt} \
    "$script_dir/"{boundary-audit.json,audit_boundaries.py,diagnose_candidate.py,run_validation.sh} \
    "$e001/provenance.json" > "$out/input-sha256.txt"
timed reference "$baseline_tree" .venv/bin/python -m "$module" reference \
    --split val --benchmark "$benchmark" --evaluation-manifest "$evaluation_manifest" --output "$out/reference"
timed baseline "$baseline_tree" .venv/bin/python -m "$module" replay \
    --split val --benchmark "$benchmark" --evaluation-manifest "$evaluation_manifest" --body-models "$models" --output "$out/baseline"
timed candidate "$candidate_tree" .venv/bin/python -m "$module" replay \
    --split val --benchmark "$benchmark" --evaluation-manifest "$evaluation_manifest" --body-models "$models" \
    --placement-overrides "$out/placement-overrides.json" --output "$out/candidate"
timed score "$evaluation_tree" .venv/bin/python -m "$module" score \
    --split val --benchmark "$benchmark" --evaluation-manifest "$evaluation_manifest" --reference "$out/reference" \
    --baseline "$out/baseline" --candidate "$out/candidate" --output "$out/report.json"
timed disabled "$candidate_tree" .venv/bin/python -m "$module" replay \
    --split val --benchmark "$benchmark" --evaluation-manifest "$evaluation_manifest" --body-models "$models" \
    --placement-overrides "$out/disabled-overrides.json" --output "$out/disabled"
timed frame-quality "$candidate_tree" env PYTHONPATH="$candidate_tree" .venv/bin/python "$script_dir/diagnose_candidate.py" \
    --benchmark "$benchmark" --evaluation-manifest "$evaluation_manifest" --body-models "$models" --e001 "$e001" --output-dir "$out"
(
    cd "$out"
    sha256sum -- reference/* baseline/* candidate/* disabled/* report.json frame-quality.json \
        placement-overrides.json disabled-overrides.json time-*.txt diff-stat.txt placement.patch input-sha256.txt
) > "$out/output-sha256.txt"
