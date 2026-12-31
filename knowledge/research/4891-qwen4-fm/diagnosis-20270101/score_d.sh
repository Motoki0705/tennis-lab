#!/usr/bin/env bash
# D beside C, from the files of LSF 4986 that the owner of D has fetched. They are only read,
# and all output is under issue-4891-cd-diagnosis. CPU, 1.5 minutes. The tables of record are
# those of the owner: issue-4891-events/mono_scene_fm/analyze/e84d1a742.
set -euo pipefail
R=/home/kamimura/projects/tennis-lab/.worktree-outputs
RUN=$R/issue-4891-events/mono_scene_fm/evaluate/e036-d/20261230T144442Z-9df4
D=knowledge/research/4891-qwen4-fm/diagnosis-20270101
OUT=$R/issue-4891-cd-diagnosis/mono_scene_fm
PY=.venv/bin/python
[[ -s $RUN/fetched.sha256 ]] || { echo "not fetched: $RUN" >&2; exit 1; }
export PYTHONPATH="$PWD:$PWD/$D" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1
"$PY" -m src.tasks.mono_scene_fm.events.compare \
    --runs "$R/issue-4891-events/mono_scene_fm/evaluate/e035-selfcorrect/20261229T085339Z-5631/result-files" \
           "$RUN/result-files" \
    --root "$R/issue-4891-carry/mono_scene_fm/local/inputs" \
    --frames "$R/issue-4891-selfcorrect/mono_scene_fm/versions/allmatch-frames-768-v1" \
    --events "$R/issue-4891-events/table/v3/allmatch-events-v1.json" \
    --ckpt /home/kamimura/projects/tennis-lab/ckpt \
    --output "$OUT/analyze/c-d-score" >"$OUT/analyze/c-d-score.log"
"$PY" "$D/d_report.py" "$OUT/analyze/c-d-score" | tee "$OUT/analyze/c-d-report.txt"
