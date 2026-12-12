#!/usr/bin/env bash
set -euo pipefail

court_mode=$1
run_dir=$(realpath -- "${2:?Pass the prepared run directory}")
shift 2
repo=${TENNIS_REPO:-$(git rev-parse --show-toplevel)}
cd -- "$repo"
commit=ed859de9cc546ec3f3ca1f40b70ba3c07f72e79f
if [[ $(git rev-parse HEAD) != "$commit" ]]; then
  printf 'Set TENNIS_REPO to a checkout of %s\n' "$commit" >&2
  exit 2
fi

match=tennis_multiview/matches/match_001
overrides=(
  event_detection.method=rule
  court_side.evidence=player
  player_association.players_per_side=2
  people_models.runtime.rfdetr_l.precision=fp16
  people_models.runtime.rtmpose_x.precision=fp16
  output_directory=scene-output
)
case "$court_mode" in
  clip)
    artifact_root="$run_dir/artifacts"
    ;;
  video_shared)
    artifact_root="$run_dir/data/$match"
    overrides+=(
      court_kp.mode=video_shared
      court_kp.video_shared.action=load
      court_kp.video_shared.directory=scene/court
      court_kp.video_shared.match_id=match_001
      court_kp.video_shared.artifact_digest=84a5fb641887077280f317bab16e476f0ae865f809fdb2b66a063067144b2b32
      court_kp.video_shared.drift_directory=scene/court_drift
      court_kp.video_shared.drift_digest=b6cb3242158894c61e5dc040773034bcd928a28d509c4cca8ed35a2834f2045a
    )
    ;;
  *)
    printf 'Unknown court mode %s\n' "$court_mode" >&2
    exit 2
    ;;
esac

printf -v serialized '"%s",' "${overrides[@]}"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
exec /usr/bin/time -f 'wall_seconds=%e\nmax_rss_kib=%M' \
  .venv/bin/python -B -m src.tennis_scene.scripts.run_video_batch \
  "paths.data_root=$run_dir/data" "paths.output_root=$run_dir" \
  "paths.cache_root=$run_dir/cache" "paths.artifact_root=$artifact_root" \
  "paths.checkpoint_root=${I3476_CHECKPOINT_ROOT:-$repo/ckpt}" \
  "paths.external_asset_root=${I3476_EXTERNAL_ASSET_ROOT:-$repo/third_party}" \
  "match_directory=$match" 'clip_ids=[match_001/clip_027]' \
  progress_directory=progress continue_on_error=false batching.enabled=true \
  "pipeline_overrides=[${serialized%,}]" "$@"
