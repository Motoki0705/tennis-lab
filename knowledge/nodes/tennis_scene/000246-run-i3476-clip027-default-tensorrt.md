---
id: run-i3476-clip027-default-tensorrt
type: run
task: tennis_scene
sequence: 246
recorded_at: '2026-12-12'
title: 人物5モデルのTensorRT FP16既定でclip_027を再構成
issue: 3476
provider: codex
session: 01a263e9-f697-7f50-bd8e-639c283f4a29
date: '2026-12-12'
status: done
summary_impact: updated
config:
  implementation: d2288989d2cc404d028ae28a04c7f2cdab6f356a
  data: meiji_4cam/video_000/clip_027
  registered_clip: match_001/clip_027
  detector: rfdetr-l
  pose: rtmpose-x
  people_backend: tensorrt
  people_precision: fp16
  court_mode: video_shared
  court_digest: 84a5fb641887077280f317bab16e476f0ae865f809fdb2b66a063067144b2b32
  drift_digest: b6cb3242158894c61e5dc040773034bcd928a28d509c4cca8ed35a2834f2045a
metrics:
  command_wall_seconds: 491.95
  command_max_rss_kib: 4623872
  completed_components: 48
  detected_camera_frames: 940
  exported_frames: 235
  exported_cameras: 4
  measured_tensorrt_models: 5
repro:
  commit: 622cdb14215d4a7bb47b03d52115f2d26279427d
  branch: codex/parent-3476-issue-3476-primary
  remote: git@github.com:Motoki0705/tennis-lab.git
  command: 'timeout --kill-after=20s 1500s bash /mnt/wsl/tennis-data/home/kamimura/projects/tennis-lab/.worktree-outputs/parent-3476-issue-3476-primary/i3476-tensorrt-plan/scene-smoke-isolated.sh '
artifacts:
  run_dir: knowledge/runs/run-i3476-clip027-default-tensorrt
  log: .training_queue/logs/0-8202914338337775636_2026-12-12T14-27-41-662224363Z_1080712_i3476-clip027-default-tensorrt.log
parents:
- run-i3476-tensorrt-install-parity
- run-i3476-clip027-shared-court
relations: []
papers: []
tags: []
---

## 考察 / Findings

固定7本の `clip_027` を、人物モデルの上書きとコンポーネントcacheのない状態で標準の `run_video_batch` にかけた。4本の動画のSHA-256と、登録済み共有コート・ドリフトのダイジェストを先行実行と照合した。共有queueの `all` 枠で独立cloneの `d2288989d2cc404d028ae28a04c7f2cdab6f356a` を実行した。キュー記録の `622cdb142` との差はテストの修正だった。

標準再構成と公開が491.95秒で完了した。48コンポーネントが実行され、完了マーカーと出力を照合し、4カメラ・235フレームの SceneResult v3 を標準readerで `status=ok` と確認した。 [成果物の場所とSHA-256](../../runs/run-i3476-clip027-default-tensorrt/verification.json)

TensorRT FP16 として記録された5モデルは各1回ロードした。全モデルについて、ロードしたplanのSHA-256が導入時の記録と一致し、RF-DETR-L 940、RTMPose-X 815、CLIP-ReID 425、HMR2 30、GVHMR 1の推論バッチが成功した。 [実行バッチとplanの照合](../../runs/run-i3476-clip027-default-tensorrt/verification.json) · [生成時のバンドル](../../runs/run-i3476-tensorrt-install-parity/engine-inventory.json)

固定7本での同条件の速度比較と、選手ID・三角測量・3D配置の品質は未確認。先行する PyTorch FP16 の動作確認とはGPUの記録設定と使用したボール検出の重みが異なる。 [PyTorch FP16の動作確認](000244-run-i3476-clip027-shared-court.md)

再現入口に、エンジンを作成済みの実行checkoutと専用作業ディレクトリを渡す。作業ディレクトリには試合・クリップのマニフェスト、固定4動画、共有コートとドリフトの固定済み成果物を用意する。共有 training queue の `all` 枠で起動する。 [再現入口](../../runs/run-i3476-clip027-default-tensorrt/repro.sh) · [キューの記録](../../runs/run-i3476-clip027-default-tensorrt/queue-repro.sh)
