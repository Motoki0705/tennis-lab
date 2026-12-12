---
id: run-i3476-clip027-shared-court
type: run
task: tennis_scene
sequence: 244
recorded_at: '2026-12-11'
title: 新しい既定の人物モデルで固定セットの clip_027 を再構成
issue: 3476
provider: codex
session: 01a263e9-f697-7f50-bd8e-639c283f4a29
date: '2026-12-11'
status: done
summary_impact: updated
config:
  data: meiji_4cam/video_000/clip_027
  registered_clip: match_001/clip_027
  detector: rfdetr-l
  pose: rtmpose-x
  people_precision: cuda_autocast_fp16
  court_mode: video_shared
  court_digest: 84a5fb641887077280f317bab16e476f0ae865f809fdb2b66a063067144b2b32
  drift_digest: b6cb3242158894c61e5dc040773034bcd928a28d509c4cca8ed35a2834f2045a
metrics:
  command_wall_seconds: 445.96
  completed_components: 48
  detected_camera_frames: 940
  exported_frames: 235
repro:
  commit: ed859de9cc546ec3f3ca1f40b70ba3c07f72e79f
  branch: codex/parent-3476-issue-3476-primary
  remote: git@github.com:Motoki0705/tennis-lab.git
  command: test "$(git rev-parse HEAD)" = ed859de9cc546ec3f3ca1f40b70ba3c07f72e79f
    && exec bash /mnt/wsl/tennis-data/home/kamimura/projects/tennis-lab/.worktree-outputs/parent-3476-issue-3476-primary/i3476-clip027-shared-court/run.sh
artifacts:
  run_dir: knowledge/runs/run-i3476-clip027-shared-court
  log: .training_queue/logs/0-8203023202813553961_2026-12-11T08-13-17-186446038Z_361204_i3476-clip027-shared-court.log
parents:
- run-i3476-clip027-clip-court
relations: []
papers: []
tags: []
---

初回と同じコードおよび4本の動画を使い、試合に登録済みの共有コートとドリフト診断を `video_shared` で読み込んだ。コンポーネントの cache は空の状態で開始した。CPUで動画のハッシュ、フレーム数、解像度と登録データの一致を照合した。適用したドリフト判定は3カメラで正常、cam3 で `drift_unobservable` の警告だった。 [再現入口](../../runs/run-i3476-clip027-shared-court/repro.sh) · [実行時のコマンド](../../runs/run-i3476-clip027-shared-court/launch.sh) · [キューの記録](../../runs/run-i3476-clip027-shared-court/queue-repro.sh)

共有 training queue の `all` 枠で標準の `run_video_batch` が48コンポーネントを完了した。コマンドの実測 wall は445.96秒だった。RF-DETR-L と RTMPose-X は CUDA autocast FP16 を使い、既定の選択子で動作した。`annotation.json` の完了マーカーと出力を照合し、標準 reader で4カメラ・235フレームの SceneResult v3 を `status=ok` で読めた。 [出力先・ハッシュ・実行状態](../../runs/run-i3476-clip027-shared-court/verification.json)

確認範囲はこの1クリップの完走と公開まで。固定7本での E2E 速度と、選手ID・三角測量・3D配置の品質は未確認。

再現入口には `data/tennis_multiview/matches/match_001` を含む専用作業ディレクトリを渡す。`match.json` と `clips/clip_027` のマニフェスト・4動画を用意する。共有コート経路には `scene/court` と `scene/court_drift` の固定済み成果物も用意する。`TENNIS_REPO` に実行コミットの checkout を指定し、`rfdetr` extra を含む venv から共有 training queue の `all` 枠で起動する。
