#!/usr/bin/env bash
set -euo pipefail
repo=$(git rev-parse --show-toplevel)
run_dir=$(realpath "${1:?Pass the prepared run directory}")
checkpoint_root=$(realpath "$repo/ckpt")
external_root=$(realpath "$repo/third_party")
cd "$repo"

match=tennis_multiview/matches/match_001
overrides=(
    event_detection.method=rule
    court_side.evidence=player
    player_association.players_per_side=2
    output_directory=scene-output
    court_kp.mode=video_shared
    court_kp.video_shared.action=load
    court_kp.video_shared.directory=scene/court
    court_kp.video_shared.match_id=match_001
    court_kp.video_shared.artifact_digest=84a5fb641887077280f317bab16e476f0ae865f809fdb2b66a063067144b2b32
    court_kp.video_shared.drift_directory=scene/court_drift
    court_kp.video_shared.drift_digest=b6cb3242158894c61e5dc040773034bcd928a28d509c4cca8ed35a2834f2045a
)
printf -v serialized '"%s",' "${overrides[@]}"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
exec /usr/bin/time -f 'wall_seconds=%e\nmax_rss_kib=%M' -o "$run_dir/timing.txt" \
    .venv/bin/python -B -m src.tennis_scene.scripts.run_video_batch \
    "paths.data_root=$run_dir/data" "paths.output_root=$run_dir" \
    "paths.cache_root=$run_dir/cache" "paths.artifact_root=$run_dir/data/$match" \
    "paths.checkpoint_root=$checkpoint_root" "paths.external_asset_root=$external_root" \
    "match_directory=$match" 'clip_ids=[match_001/clip_027]' \
    progress_directory=progress continue_on_error=false batching.enabled=true \
    record_cuda=true record_cuda_synchronize=false \
    "pipeline_overrides=[${serialized%,}]" "${@:2}"
