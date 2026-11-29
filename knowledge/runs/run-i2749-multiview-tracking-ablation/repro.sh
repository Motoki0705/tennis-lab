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
    downstream)
        progress=${MEIJI_V5_PROGRESS:-"$archives/parent-2278-issue-2363-primary/i2363/i2363-all-v1/all/progress/d1df39596d4f47f1896cb535191e7040/progress.json"}
        scene_output=${MEIJI_I2749_SCENE_OUTPUT:-"$output/diagnostic/downstream"}
        .venv/bin/python -B knowledge/runs/run-i2749-multiview-tracking-ablation/downstream.py "${common[@]}" --output "$scene_output" --progress "$progress" --replay "$output/diagnostic/replay" "$@"
        ;;
    score-diagnostic)
        CUDA_VISIBLE_DEVICES='' .venv/bin/python -B knowledge/runs/run-i2749-multiview-tracking-ablation/evaluate.py "${common[@]}" --output "$output/diagnostic/score" --label-file knowledge/runs/run-i2749-multiview-tracking-ablation/clip_014_diagnostic_labels.json --review "$output/review/clip_014" --replay "$output/diagnostic/replay" "$@"
        ;;
    render-diagnostic)
        CUDA_VISIBLE_DEVICES='' .venv/bin/python -B knowledge/runs/run-i2749-multiview-tracking-ablation/render_comparison.py "${common[@]}" --output "$output/diagnostic/comparison" --replay "$output/diagnostic/replay" --scenes "$output/diagnostic/downstream" --faces ckpt/body_models/smplh/neutral/model.npz --regressor ckpt/body_models/gvhmr/smpl_neutral_J_regressor.pt "$@"
        ;;
    replay-structural)
        CUDA_VISIBLE_DEVICES='' .venv/bin/python -B knowledge/runs/run-i2749-multiview-tracking-ablation/replay.py "${common[@]}" --output "$output/structural" --nonholdout-structural "$@"
        ;;
    *)
        printf 'Usage: %s [baseline|baseline-diagnostic|review|annotation|cache-audit|replay-diagnostic|downstream|score-diagnostic|render-diagnostic|replay-structural]\n' "$0" >&2
        exit 2
        ;;
esac
