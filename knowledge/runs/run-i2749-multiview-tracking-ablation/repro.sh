#!/usr/bin/env bash
set -euo pipefail

root=$(dirname "$(git rev-parse --path-format=absolute --git-common-dir)")
archives=${MEIJI_ARCHIVED_OUTPUTS:-"$root/.worktree-outputs"}
bundle=${MEIJI_V5_BUNDLE:-data/tennis_multiview/processed/meiji_4cam/benchmarks/multiview-v5}
candidates=${MEIJI_V5_CANDIDATES:-"$archives/parent-1739-issue-2444-primary/i2444/refine/timing/meiji4"}
observations=${MEIJI_V5_OBSERVATIONS:-"$archives/parent-2278-issue-2363-primary/i2363/i2363-all-v1/inputs/dataset/videos"}
tracks=${MEIJI_V5_TRACKS:-"$archives/parent-1739-issue-2445-primary/i2445/integrated/meiji4"}
output=${MEIJI_I2749_OUTPUT:-outputs/i2749_multiview_tracking}
mode=${1:-baseline}
if [[ $# -gt 0 ]]; then shift; fi

export PYTHONPATH=.
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
common=(--bundle "$bundle" --candidates "$candidates" --observations "$observations" --tracks "$tracks")
case "$mode" in
    baseline)
        CUDA_VISIBLE_DEVICES='' .venv/bin/python -B knowledge/runs/run-i2749-multiview-tracking-ablation/benchmark.py "${common[@]}" --output "$output/baseline"
        ;;
    baseline-diagnostic)
        CUDA_VISIBLE_DEVICES='' .venv/bin/python -B knowledge/runs/run-i2749-multiview-tracking-ablation/benchmark.py "${common[@]}" --output "$output/diagnostic" --diagnostic-only
        ;;
    review)
        CUDA_VISIBLE_DEVICES='' .venv/bin/python -B knowledge/runs/run-i2749-multiview-tracking-ablation/review.py "${common[@]}" --output "$output" "$@"
        ;;
    annotation)
        CUDA_VISIBLE_DEVICES='' .venv/bin/python -B knowledge/runs/run-i2749-multiview-tracking-ablation/annotation_units.py "${common[@]}" --output "$output" --baseline "$output/baseline/baseline.json" "$@"
        ;;
    cache-audit)
        CUDA_VISIBLE_DEVICES='' .venv/bin/python -B knowledge/runs/run-i2749-multiview-tracking-ablation/cache_audit.py "${common[@]}" --output "$output" --checkpoint ckpt/player_association/person_vit_clip_reid.pth "$@"
        ;;
    replay-diagnostic)
        CUDA_VISIBLE_DEVICES='' .venv/bin/python -B knowledge/runs/run-i2749-multiview-tracking-ablation/replay.py "${common[@]}" --output "$output/diagnostic/replay" "$@"
        ;;
    downstream|downstream-dev)
        progress=${MEIJI_V5_PROGRESS:-"$archives/parent-2278-issue-2363-primary/i2363/i2363-all-v1/all/progress/d1df39596d4f47f1896cb535191e7040/progress.json"}
        replay="$output/diagnostic/replay"
        scene_output=${MEIJI_I2749_SCENE_OUTPUT:-"$output/diagnostic/downstream"}
        experiment=()
        if [[ "$mode" == downstream-dev ]]; then
            replay="$output/dev"
            scene_output=${MEIJI_I2749_SCENE_OUTPUT:-"$output/dev/downstream"}
            experiment=(--ablation-report "$replay/dev.json")
        fi
        .venv/bin/python -B knowledge/runs/run-i2749-multiview-tracking-ablation/downstream.py "${common[@]}" --output "$scene_output" --progress "$progress" --replay "$replay" "${experiment[@]}" "$@"
        ;;
    score-diagnostic)
        CUDA_VISIBLE_DEVICES='' .venv/bin/python -B knowledge/runs/run-i2749-multiview-tracking-ablation/evaluate.py "${common[@]}" --output "$output/diagnostic/score" --label-file knowledge/runs/run-i2749-multiview-tracking-ablation/clip_014_diagnostic_labels.json --review "$output/review/clip_014" --replay "$output/diagnostic/replay" "$@"
        ;;
    render-diagnostic)
        CUDA_VISIBLE_DEVICES='' .venv/bin/python -B knowledge/runs/run-i2749-multiview-tracking-ablation/render_comparison.py "${common[@]}" --output "$output/diagnostic/comparison" --replay "$output/diagnostic/replay" --scenes "$output/diagnostic/downstream" --faces ckpt/body_models/smplh/neutral/model.npz --regressor ckpt/body_models/gvhmr/smpl_neutral_J_regressor.pt "$@"
        ;;
    render-dev)
        CUDA_VISIBLE_DEVICES='' .venv/bin/python -B knowledge/runs/run-i2749-multiview-tracking-ablation/render_comparison.py "${common[@]}" --output "$output/dev/comparison" --per-clip-output --replay "$output/dev" --scenes "$output/dev/downstream" --faces ckpt/body_models/smplh/neutral/model.npz --regressor ckpt/body_models/gvhmr/smpl_neutral_J_regressor.pt "$@"
        ;;
    replay-structural)
        CUDA_VISIBLE_DEVICES='' .venv/bin/python -B knowledge/runs/run-i2749-multiview-tracking-ablation/replay.py "${common[@]}" --output "$output/structural" --nonholdout-structural "$@"
        ;;
    verify-repair)
        CUDA_VISIBLE_DEVICES='' .venv/bin/python -B knowledge/runs/run-i2749-multiview-tracking-ablation/verify_repair.py "${common[@]}" --output "$output/review_round1" --recorded "$output" "$@"
        ;;
    review-atlas)
        CUDA_VISIBLE_DEVICES='' .venv/bin/python -B knowledge/runs/run-i2749-multiview-tracking-ablation/annotation_atlas.py "${common[@]}" --output "$output/atlas" --packets "$output/annotation" "$@"
        ;;
    candidate-gt)
        CUDA_VISIBLE_DEVICES='' .venv/bin/python -B knowledge/runs/run-i2749-multiview-tracking-ablation/candidate_labels.py "${common[@]}" --output "$output/ground_truth" --packets "$output/annotation" --atlases "$output/atlas" --visual-reviews knowledge/runs/run-i2749-multiview-tracking-ablation/visual_reviews.json "$@"
        ;;
    missing-causes)
        CUDA_VISIBLE_DEVICES='' .venv/bin/python -B knowledge/runs/run-i2749-multiview-tracking-ablation/missing_causes.py "${common[@]}" --output "$output" --ground-truth "$output/ground_truth" --baseline "$output/baseline/baseline.json" --review "$output/review" --anchor-labels knowledge/runs/run-i2749-multiview-tracking-ablation/clip_022_anchor_labels.json --anchor-labels knowledge/runs/run-i2749-multiview-tracking-ablation/clip_062_anchor_labels.json "$@"
        ;;
    ablation-dev)
        CUDA_VISIBLE_DEVICES='' .venv/bin/python -B knowledge/runs/run-i2749-multiview-tracking-ablation/ablation.py "${common[@]}" --output "$output/dev" --ground-truth "$output/ground_truth" --appearance-audit "$output/appearance.json" "$@"
        ;;
    freeze|ablation-test)
        action=run
        if [[ "$mode" == freeze ]]; then action=freeze; fi
        CUDA_VISIBLE_DEVICES='' .venv/bin/python -B knowledge/runs/run-i2749-multiview-tracking-ablation/frozen_test.py "$action" "${common[@]}" --output "$output/test" --ground-truth "$output/ground_truth" --appearance-audit "$output/appearance.json" --dev "$output/dev/dev.json" --frozen "$output/frozen.json" "$@"
        ;;
    *)
        printf 'Usage: %s [baseline|baseline-diagnostic|review|annotation|cache-audit|replay-diagnostic|downstream|downstream-dev|score-diagnostic|render-diagnostic|render-dev|replay-structural|verify-repair|review-atlas|candidate-gt|missing-causes|ablation-dev|freeze|ablation-test]\n' "$0" >&2
        exit 2
        ;;
esac
