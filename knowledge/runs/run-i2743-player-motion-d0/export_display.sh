#!/usr/bin/env bash
# Exercise the normal Blender bundle CLI on one frozen Meiji clip, on CPU.
set -euo pipefail
export CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTHONPATH=. MPLBACKEND=Agg
run=knowledge/runs/run-i2743-player-motion-d0
out=${1:?Pass a new output directory under outputs/}
benchmark=data/tennis_multiview/processed/meiji_4cam/benchmarks/multiview-v5
mkdir -p "$out"
fragment=$(.venv/bin/python - "$benchmark" "$out" "$run" <<'PY'
import hashlib
import json
import sys
from pathlib import Path

root, output, run = map(Path, sys.argv[1:])
output.resolve().relative_to(Path("outputs").resolve())
m = json.loads((run / "evaluation-manifest.json").read_text())
c = next(c for c in m["clips"] if c["clip_id"] == "video_000/clip_024")
assert c["split"] == "val"
for ref in (c["scene"], c["scene_metadata"]):
    with (root / ref["path"]).open("rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == ref["sha256"]
meta = json.loads((root / c["scene_metadata"]["path"]).read_text())
for filename, camera in zip(meta["video_paths"], c["cameras"], strict=True):
    with Path(filename).open("rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == camera["sha256"]
print(c["scene"]["path"])
PY
)
output_rel=$(.venv/bin/python -c 'import pathlib, sys; print(pathlib.Path(sys.argv[1]).resolve().relative_to(pathlib.Path("outputs").resolve()))' "$out")
for mode in default no-fill; do
    override=()
    if [[ $mode == no-fill ]]; then
        override=(player_max_gap_frames=0)
    fi
    .venv/bin/python -m src.tennis_scene.scripts.export_blender \
        "paths.artifact_root=$benchmark" "input=$fragment" camera_id=cam0 \
        "output=$output_rel/$mode" "hydra.run.dir=$out/hydra-$mode" "${override[@]}"
done
