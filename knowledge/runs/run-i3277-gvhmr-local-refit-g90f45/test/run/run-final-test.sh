#!/usr/bin/env bash
# #3277 final test: run the preregistered evaluation exactly once (CPU only).
set -euo pipefail
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1
prereg="${1:?Expected the full commit containing the registration}"
path=knowledge/research/meiji-player-gap-heading/state.md
trees=/home/kamimura/projects/tennis-lab/.claude/worktrees
evaluation="$trees/parent-3277-final-test-evaluation"
candidate="$trees/parent-3277-final-test-candidate"
run=$(cd "$(dirname "$0")" && pwd -P)
models=$(realpath -e /home/kamimura/projects/tennis-lab/ckpt/body_models)
module=src.tennis_scene.evaluation.body_placement
[[ "$prereg" =~ ^[0-9a-f]{40}$ ]]
[[ $(git -C "$evaluation" rev-parse HEAD) == 9bdf7f649946b5942475cb6eb52db7cb39ac7c28 ]]
[[ -z $(git -C "$evaluation" status --porcelain=v1 --untracked-files=all --ignore-submodules=none) ]]
[[ -z $(git -C "$candidate" status --porcelain=v1 --untracked-files=all --ignore-submodules=none) ]]
git -C "$evaluation" show "$prereg:$path" > "$run/state.md"
sha256sum "$run/state.md" "$0" > "$run/inputs.sha256"
# Registered score command and paths, parsed by the evaluation checkout's own reader.
(cd "$evaluation" && PYTHONPATH="$evaluation" .venv/bin/python -P - "$prereg" "$path" "$run/registration.json") <<'PY'
import json, sys
from src.tennis_scene.evaluation.body_placement.preregistration import read_preregistration
from src.utils.paths import PROJECT_ROOT
reg, command = read_preregistration(PROJECT_ROOT, sys.argv[1], sys.argv[2])
json.dump({"experiment_id": reg.experiment_id, "commit": reg.commit, "state_sha256": reg.sha256,
           "placement_overrides": reg.placement_overrides, "evaluation_command": command},
          open(sys.argv[3], "w"), indent=2, ensure_ascii=False)
PY
mapfile -t score_cmd < <(jq -er '.evaluation_command[]' "$run/registration.json")
registered_commit=$(jq -er .commit "$run/registration.json")
[[ $(git -C "$candidate" rev-parse HEAD) == "$registered_commit" ]]
arg() { jq -er --arg k "$1" '.evaluation_command as $c | ($c | index($k)) as $i | $c[$i + 1]' "$run/registration.json"; }
bench=$(arg --benchmark); reference=$(arg --reference); baseline=$(arg --baseline)
cand_out=$(arg --candidate); report=$(arg --output)
for p in "$reference" "$baseline" "$cand_out" "$report"; do [[ ! -e "$p" ]]; done
loc=(--preregistration-commit "$prereg" --preregistration-path "$path")
common=(--split test --benchmark "$bench")
invoke() {
    local name=$1 repo=$2
    shift 2
    (
        cd "$repo"
        export PYTHONPATH="$repo"
        printf '%q ' .venv/bin/python "$@" > "$run/$name.command.txt"; printf '\n' >> "$run/$name.command.txt"
        printf '[%s] cwd=%s commit=%s\n' "$name" "$PWD" "$(git rev-parse HEAD)"
        /usr/bin/time -f 'Wall elapsed seconds: %e\nPeak RSS KiB: %M\nExit: %x' -o "$run/$name.time" \
            .venv/bin/python "$@" 2>&1 | tee "$run/$name.log"
    )
}
invoke reference "$evaluation" -m "$module" reference "${common[@]}" --output "$reference" "${loc[@]}"
invoke baseline "$evaluation" -m "$module" replay "${common[@]}" --body-models "$models" --output "$baseline" "${loc[@]}"
invoke candidate "$candidate" -m "$module" replay "${common[@]}" --body-models "$models" --output "$cand_out" "${loc[@]}"
invoke score "$evaluation" "${score_cmd[@]}" "${loc[@]}"
(cd "$(dirname "$report")" && find reference baseline candidate report.json -type f -print0 | sort -z | xargs -0 sha256sum) > "$run/outputs.sha256"
echo "final test finished"
