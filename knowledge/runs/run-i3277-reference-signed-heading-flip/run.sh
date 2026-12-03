#!/usr/bin/env bash
set -euo pipefail
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1
worker=$(git rev-parse --show-toplevel)
worktrees=$(dirname "$worker")
eval_tree="$worktrees/parent-3277-issue-3308-e002-evaluation"
main_tree=$(dirname "$(git rev-parse --path-format=absolute --git-common-dir)")
evidence="$worker/outputs/e012"
run="${1:?Expected a new or existing run directory in outputs/e012}"
mode="${2:-all}"
shift 2
[[ -d "$run" && $(realpath "$run") == "$(realpath "$evidence")"/* ]]
[[ $(git -C "$eval_tree" rev-parse HEAD) == 9bdf7f649946b5942475cb6eb52db7cb39ac7c28 ]]
[[ -z $(git -C "$eval_tree" status --porcelain=v1 --ignore-submodules=none) ]]
export PYTHONPATH="$eval_tree"
cd "$eval_tree"
printf 'worker HEAD %s\n' "$(git -C "$worker" rev-parse HEAD)"
printf 'evaluation HEAD %s\n' "$(git rev-parse HEAD)"
if [[ "$mode" == all || "$mode" == diagnose ]]; then
    command=(.venv/bin/python "$evidence/diagnose.py"
        --benchmark "$main_tree/data/tennis_multiview/processed/meiji_4cam/benchmarks/multiview-v6"
        --manifest "$eval_tree/knowledge/runs/run-i2743-player-motion-d0/evaluation-manifest.json"
        --e002 "$worktrees/parent-3277-issue-3308-e002/outputs/e002/validation.nZiPJn"
        --e006 "$worktrees/parent-3277-issue-3308-e006/outputs/e006/diagnosis.Qf1mk0/diagnosis/scored-frames.csv"
        --e008 "$worktrees/parent-3277-issue-3308-e008/outputs/e008/validation.gxtvym/recovered-frames.csv"
        --regressor "$main_tree/ckpt/body_models/gvhmr/smpl_coco17_J_regressor.pt"
        --out "$run/diagnosis" "$@")
    printf '%q ' "${command[@]}"
    printf '\n'
    /usr/bin/time -f 'Wall elapsed seconds: %e\nPeak RSS KiB: %M\nExit: %x' -o "$run/diagnose.time" "${command[@]}"
fi
if [[ "$mode" == all || "$mode" == render ]]; then
    visual="$evidence/visual"
    if [[ "$mode" == render ]]; then
        visual="$run/visual"
    fi
    command=(.venv/bin/python "$evidence/render.py" --plan "$run/diagnosis/render-plan.json" --visual "$visual")
    printf '%q ' "${command[@]}"
    printf '\n'
    /usr/bin/time -f 'Wall elapsed seconds: %e\nPeak RSS KiB: %M\nExit: %x' -o "$run/render.time" "${command[@]}"
fi
