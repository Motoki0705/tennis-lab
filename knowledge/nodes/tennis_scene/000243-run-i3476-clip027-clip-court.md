---
id: run-i3476-clip027-clip-court
type: run
task: tennis_scene
sequence: 243
recorded_at: '2026-12-11'
title: 人物モデル既定の動作確認（単独コート校正で停止）
issue: 3476
provider: codex
session: 01a263e9-f697-7f50-bd8e-639c283f4a29
date: '2026-12-11'
status: failed
summary_impact: none
config:
  data: meiji_4cam/video_000/clip_027
  registered_clip: match_001/clip_027
  detector: rfdetr-l
  pose: rtmpose-x
  people_precision: cuda_autocast_fp16
  court_mode: clip
metrics:
  exit_code: 1
  command_wall_seconds: 206.18
  detected_camera_frames: 940
  best_court_inliers: 7
repro:
  commit: ed859de9cc546ec3f3ca1f40b70ba3c07f72e79f
  branch: codex/parent-3476-issue-3476-primary
  remote: git@github.com:Motoki0705/tennis-lab.git
  command: test "$(git rev-parse HEAD)" = ed859de9cc546ec3f3ca1f40b70ba3c07f72e79f
    && exec bash /mnt/wsl/tennis-data/home/kamimura/projects/tennis-lab/.worktree-outputs/parent-3476-issue-3476-primary/i3476-clip027/run.sh
artifacts:
  run_dir: knowledge/runs/run-i3476-clip027-clip-court
  log: .training_queue/logs/0-8203025884695116287_2026-12-11T07-28-35-304883712Z_318657_i3476-clip027-default-people.log
parents: []
relations: []
papers: []
tags: []
---

固定7本のうち `clip_027`（4カメラ、235フレーム）を `run_video_batch` で実行した。選択子は設定の既定値を使い、人物検出と2D姿勢の精度は CUDA autocast FP16 を指定した。共有 training queue の `all` 枠で、コマンドの実測 wall は206.18秒だった。 [再現入口](../../runs/run-i3476-clip027-clip-court/repro.sh) · [実行時のコマンド](../../runs/run-i3476-clip027-clip-court/launch.sh) · [キューの記録](../../runs/run-i3476-clip027-clip-court/queue-repro.sh)

RF-DETR-L は4カメラ計940フレームの検出を完了した。cam0 の先頭フレームではコート候補の支持点が最大7点で、採用基準の8点を満たさず `CourtRegionUnavailable` で停止した。RTMPose-X と scene の公開は再試行で検証した。 [共有コート経路での再試行](000244-run-i3476-clip027-shared-court.md)
