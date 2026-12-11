#!/usr/bin/env bash
set -euo pipefail
smoke_dir=$(cd -- "$(dirname -- "$0")" && pwd -P)
export PYTHONPATH="$PWD/outputs/i3476-rfdetr-deps:$PWD"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
exec /usr/bin/time -f 'wall_seconds=%e\nmax_rss_kib=%M' -o "$smoke_dir/timing.txt" \
  .venv/bin/python -B -m src.tennis_scene.scripts.run_video_batch \
  "paths.data_root=$smoke_dir/data" "paths.output_root=$smoke_dir" \
  "paths.cache_root=$smoke_dir/cache" "paths.artifact_root=$smoke_dir/artifacts" \
  paths.checkpoint_root=/home/kamimura/projects/tennis-lab/ckpt \
  paths.external_asset_root=/home/kamimura/projects/tennis-lab/third_party \
  match_directory=tennis_multiview/matches/match_001 'clip_ids=[match_001/clip_027]' \
  progress_directory=progress continue_on_error=false batching.enabled=true \
  'pipeline_overrides=["event_detection.method=rule","court_side.evidence=player","player_association.players_per_side=2","people_models.runtime.rfdetr_l.precision=fp16","people_models.runtime.rtmpose_x.precision=fp16","output_directory=scene-output"]' \
  "$@"
