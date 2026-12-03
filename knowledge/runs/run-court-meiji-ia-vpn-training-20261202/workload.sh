set -euo pipefail

usage() {
    printf 'Usage: %s vpn | recovery [CHECKPOINT_DRIVE_PATH SHA256]\n' "$0" >&2
    exit 2
}

case "${1-}" in
    vpn)
        [[ $# -eq 1 ]] || usage
        epochs=2
        ;;
    recovery)
        epochs=3
        ;;
    *) usage ;;
esac
shift

court_overrides=(
    data/processing=kp loss=default
    "data.source.scene_ids=[B00]"
    data.batch_size=8 data.num_workers=1
    mixed.train_batch_counts.synthetic_court=2 mixed.train_batch_counts.tennis_court_detector=6
    "data.augmentation.train_scales=[256]" data.augmentation.val_short_side=256
    model.transformer_encoder.dim=256 model.transformer_encoder.depth=2
    model.transformer_encoder.num_heads=4 model.transformer_encoder.ffn_dim=704
    model.decoder.size=tiny model.decoder.channels=64
    model.dense_head.kp.hidden_channels=64 model.dense_head.kp.depth=1
    training.trainer.max_epochs="$epochs" training.trainer.check_val_every_n_epoch="$epochs"
    training.trainer.log_every_n_steps=10 training.warmup_epochs=1
    training.compile.enabled=false training.early_stopping.enabled=false
    training.qualitative_logging.enabled=false training.checkpoint.save_top_k=0
    run.seed=42 run.gpus=1
)
if (($#)); then
    [[ $# -eq 2 && $2 =~ ^[0-9a-f]{64}$ ]] || usage
    checkpoint="$TENNIS_MEIJI_IA_INPUT_DIR/ckpt/resume/last.ckpt"
    mkdir -p -- "$(dirname "$checkpoint")"
    python .agents/skills/tennis-drive/scripts/drive.py download "$1" "$checkpoint" --verify
    printf '%s  %s\n' "$2" "$checkpoint" | sha256sum --check
    CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python - "$checkpoint" <<'CHECKPOINT_PY'
import sys
import torch
checkpoint = torch.load(sys.argv[1], map_location="cpu", weights_only=False, mmap=True)
assert checkpoint["epoch"] == 1 and checkpoint["global_step"] == 2210
print("resume_checkpoint_epoch=1 resume_checkpoint_global_step=2210")
CHECKPOINT_PY
    court_overrides+=(run.resume=resume/last.ckpt)
fi
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
exec timeout --signal=TERM --kill-after=15s 19m \
    python -m src.tasks.court_detection.scripts.train "${court_overrides[@]}" \
    paths.output_root="${TENNIS_MEIJI_IA_OUTPUT_DIR%/*}" \
    run.output_dir="${TENNIS_MEIJI_IA_OUTPUT_DIR##*/}" \
    paths.data_root="$TENNIS_MEIJI_IA_INPUT_DIR/data" \
    paths.checkpoint_root="$TENNIS_MEIJI_IA_INPUT_DIR/ckpt" \
    model.encoder.checkpoint_path=tennis_scene/standard-v1/dinov3/dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth \
    run.artifact_store.mode=rclone run.artifact_store.remote=gdrive \
    run.artifact_store.remote_root="$TENNIS_MEIJI_IA_DRIVE_OUTPUT_ROOT" \
    run.artifact_store.sync_interval_seconds=60
