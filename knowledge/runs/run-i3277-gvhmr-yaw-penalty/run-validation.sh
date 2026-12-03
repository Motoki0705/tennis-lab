#!/usr/bin/env bash
set -euo pipefail
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1
worker=$(git rev-parse --show-toplevel)
worktrees=$(dirname "$worker")
main_tree=$(dirname "$(git rev-parse --path-format=absolute --git-common-dir)")
artifact="$worker/outputs/e013"
output=$(realpath -e -- "${1:?Supply a new validation directory}")
prereg="${2:?Supply the preregistration commit}"
evaluation="$worktrees/parent-3277-issue-3308-e002-evaluation"
e002="$worktrees/parent-3277-issue-3308-e002/outputs/e002/validation.nZiPJn"
e008="$worktrees/parent-3277-issue-3308-e011/outputs/e011/validation.iick6Y/candidate"
benchmark=$(realpath -e "$main_tree/data/tennis_multiview/processed/meiji_4cam/benchmarks/multiview-v6")
models=$(realpath -e "$main_tree/ckpt/body_models")
manifest="$evaluation/knowledge/runs/run-i2743-player-motion-d0/evaluation-manifest.json"
module=src.tennis_scene.evaluation.body_placement
[[ "$output" == "$(realpath -e "$artifact")/validation."* && -z $(ls -A "$output") ]]
[[ "$prereg" =~ ^[0-9a-f]{40}$ ]]
git show "$prereg:outputs/e013/preregistered-configs.json" > "$output/preregistered-configs.json"
registered="$output/preregistered-configs.json"
cmp "$registered" "$artifact/preregistered-configs.json"
eval_commit=$(jq -er '.evaluation_commit' "$registered")
candidate_commit=$(jq -er '.implementation_commit' "$registered")
start_commit=$(jq -er '.start_commit' "$registered")
[[ $(git -C "$evaluation" rev-parse HEAD) == "$eval_commit" ]]
[[ $(git -C "$worker" rev-parse HEAD) == "$candidate_commit" ]]
[[ $(git -C "$worker" rev-parse "$prereg^") == "$candidate_commit" ]]
[[ -z $(git -C "$evaluation" status --porcelain=v1 --ignore-submodules=none) ]]
[[ -z $(git -C "$worker" status --porcelain=v1 --ignore-submodules=none) ]]
git diff --exit-code "$eval_commit" "$candidate_commit" -- src/tennis_scene/evaluation/body_placement
git diff --exit-code "$start_commit" "$candidate_commit" -- knowledge
jq -e '.experiment_id == "E013" and .split == "val"
    and [.candidates[].id] == ["T45", "T60", "T90"]' "$registered" >/dev/null

printf 'implementation=%s\npreregistration=%s\nevaluation=%s\n' \
    "$candidate_commit" "$prereg" "$eval_commit" > "$output/source.txt"
{
    printf '%s  %s\n' \
        "$(jq -er .benchmark_sha256 "$registered")" "$benchmark/manifest.json" \
        "$(jq -er .evaluation_manifest_sha256 "$registered")" "$manifest" \
        "$(jq -er .preflight_summary_sha256 "$registered")" "$artifact/validation.preflight-v3/summary.json" \
        "$(jq -er .replay_observer_sha256 "$registered")" "$artifact/replay-with-diagnostics.py" \
        0fc43ab5cf86765b2711bd2fe5caaf63d925fe28f28e06a7f4cd974d82e66fb5 "$e002/reference/receipt.json" \
        a66579c82324f28b0364f7ec5a7b4e76ded99ef8525a944afee71a77a0229e4c "$e002/baseline/receipt.json" \
        76b1ee099e1f49d394dec0c8be7389fd60591c25186e6a434b2b8aa8d8f61730 "$e008/receipt.json"
    awk '$2 ~ /\/ckpt\/body_models\// { print }' "$e002/input-sha256.txt"
} > "$output/input-sha256.txt"
[[ $(wc -l < "$output/input-sha256.txt") == 13 ]]
sha256sum --strict --check "$output/input-sha256.txt"
sha256sum "$0" "$registered" >> "$output/input-sha256.txt"

verify_bundle() {
    local bundle=$1
    jq -e '.split == "val" and .source_dirty == false and (.clips | length) == 11' \
        "$bundle/receipt.json" >/dev/null
    (
        cd "$bundle"
        jq -r '.clips[] | "\(.sha256)  \(.file)"' receipt.json | sha256sum --strict --check
    )
}

run() {
    local folder=$1 tree=$2 operation=$3
    shift 3
    (
        cd "$tree"
        export PYTHONPATH="$tree"
        printf '%q ' .venv/bin/python "$@" > "$folder/$operation.command.txt"
        printf '\n' >> "$folder/$operation.command.txt"
        printf '[%s %s] cwd=%s\n' "$(basename "$folder")" "$operation" "$PWD"
        /usr/bin/time -f 'Wall elapsed seconds: %e\nPeak RSS KiB: %M\nExit: %x' \
            -o "$folder/$operation.elapsed.txt" .venv/bin/python "$@" \
            2>&1 | tee "$folder/$operation.log"
    )
}

for bundle in "$e002/reference" "$e002/baseline" "$e008"; do
    verify_bundle "$bundle"
done
common=(--split val --benchmark "$benchmark" --evaluation-manifest "$manifest")
control="$output/disabled"
mkdir "$control"
jq '.disabled_control' "$registered" > "$control/overrides.json"
run "$control" "$worker" replay -m "$module" replay "${common[@]}" \
    --body-models "$models" --placement-overrides "$control/overrides.json" \
    --output "$control/candidate"
verify_bundle "$control/candidate"
jq -S '.clips' "$e008/receipt.json" > "$control/e008-clips.json"
jq -S '.clips' "$control/candidate/receipt.json" > "$control/disabled-clips.json"
diff -u "$control/e008-clips.json" "$control/disabled-clips.json"
printf 'E008 and disabled E013 agree on the SHA-256 of all 11 NPZ files.\n' \
    | tee "$control/parity.txt"

for name in T45 T60 T90; do
    folder="$output/$name"
    mkdir -p "$folder/diagnostics"
    jq -e --arg name "$name" '.candidates[] | select(.id == $name) | .overrides' \
        "$registered" > "$folder/overrides.json"
    run "$folder" "$worker" replay "$artifact/replay-with-diagnostics.py" \
        "$folder/diagnostics" replay "${common[@]}" --body-models "$models" \
        --placement-overrides "$folder/overrides.json" --output "$folder/candidate"
    verify_bundle "$folder/candidate"
    jq -e --arg commit "$candidate_commit" --slurpfile overrides "$folder/overrides.json" \
        '.commit == $commit and .placement_overrides == $overrides[0]' \
        "$folder/candidate/receipt.json" >/dev/null
    [[ $(find "$folder/diagnostics" -type f -name 'clip_*.json' | wc -l) == 11 ]]
    run "$folder" "$evaluation" score -m "$module" score "${common[@]}" \
        --reference "$e002/reference" --baseline "$e002/baseline" \
        --candidate "$folder/candidate" --output "$folder/report.json"
done
(
    cd "$output"
    find . -type f ! -name 'output-sha256.txt' -print0 |
        sort -z | xargs -0 sha256sum > output-sha256.txt
)
