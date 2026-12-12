---
id: run-i3476-tensorrt-install-parity
type: run
task: tennis_scene
sequence: 245
recorded_at: '2026-12-12'
title: 標準の人物モデル5つのエンジン生成とPyTorch出力照合
issue: 3476
provider: codex
session: 01a263e9-f697-7f50-bd8e-639c283f4a29
date: '2026-12-12'
status: failed
summary_impact: updated
config:
  implementation: d2288989d2cc404d028ae28a04c7f2cdab6f356a
  data: meiji_4cam/video_000/clip_027
  people_backend: tensorrt
  people_precision: fp16
  parity_reference: pytorch_fp32
  device: NVIDIA GeForce RTX 5060 Ti
  tensorrt: 10.14.1.48.post1
metrics:
  engine_bundles: 5
  preflight_checks_passed: 44
  detected_frames_per_backend: 20
  matched_boxes: 138
  detection_iou_p05: 0.9642537861327123
  detection_score_abs_p95: 0.0030969142913818363
  pose_crops_per_backend: 80
  pose_joints: 1360
  pose_xy_px_p95: 0.290283203125
  pose_xy_px_max: 1.38941223626222
repro:
  commit: 622cdb14215d4a7bb47b03d52115f2d26279427d
  branch: codex/parent-3476-issue-3476-primary
  remote: git@github.com:Motoki0705/tennis-lab.git
  command: 'bash /mnt/wsl/tennis-data/home/kamimura/projects/tennis-lab/.worktree-outputs/parent-3476-issue-3476-primary/i3476-tensorrt-plan/bootstrap-and-parity.sh '
artifacts:
  run_dir: knowledge/runs/run-i3476-tensorrt-install-parity
  log: .training_queue/logs/0-8202915428683383070_2026-12-12T14-09-31-316616929Z_4155181_i3476-tensorrt-bootstrap-and-parity.log
parents:
- run-meiji-rfdetr-large-accuracy
- run-meiji-topdown-pose-comparison
relations: []
papers: []
tags: []
---

## 考察 / Findings

独立cloneの `scene` 導入で RF-DETR-L、RTMPose-X、HMR2、CLIP-ReID、GVHMR の5エンジンを生成した。PyTorch 2.15.0+cu132、RTX 5060 Ti（compute capability 12.0）、TensorRT 10.14.1.48.post1 を使用した。5バンドルのハッシュ・バインディング・動作環境を検査し、preflightは44件すべて合格した。実行コードは `d2288989d2cc404d028ae28a04c7f2cdab6f356a`。キュー記録の `622cdb142` との差はテストの修正だった。 [重み・ONNX・エンジン・環境の記録](../../runs/run-i3476-tensorrt-install-parity/engine-inventory.json)

初回の依存取得はタイムアウトした。同じlockfileから取得済みのTensorRTライブラリを使って依存を揃えた。独立cloneに置いた同名のコート・ボール重みは公開版とSHA-256が異なったため退避した。公開版とサンプルを取得して固定値と照合した後、同じcloneで導入を再開した。

照合は `clip_027` の4カメラからフレーム0、60、120、180、234を選び、同じ入力でPyTorch FP32とTensorRT FP16を比べた。RF-DETR-Lは20画像で138枠すべてが対応し、欠落・追加は各0だった。枠の座標差P95は0.401 px、スコア差P95は0.00310。IoU P05は0.96425で共通基準の0.98に届かず、照合コマンドが終了コード1を返した。先行試験のIoU P05は0.96201だった。 [検出の先行試験](../player_detection/000009-run-meiji-rfdetr-large-accuracy.md)

親は #3476 の受入照合で、RF-DETR-L の共通基準未達を記録した上で既定への採用を進めると判断した。先行試験では疑似GTの選手枠に対する Recall@0.50 の差が、PyTorch FP32・FP16 と TensorRT FP16 の間で0.012ポイント以内だった。人間はその結果を含む比較をもとに TensorRT FP16 を選んだ。今回も全138枠が対応し、座標差とスコア差が小さかった。後段への影響は固定7本で比較する。 [採用時の合意](https://github.com/Motoki0705/tennis-lab/issues/4324#issuecomment-7649817306) · [先行試験の採点結果](../player_detection/000009-run-meiji-rfdetr-large-accuracy.md)

RTMPose-Xは同じPyTorch検出枠から得た80 cropの1,360関節で基準内だった。座標差P95は0.290 px、最大1.389 px、confidence差P95は0.00448。人物モデルの下流への影響と固定7本の速度は未確認。 [出力照合の指標と基準](../../runs/run-i3476-tensorrt-install-parity/parity-metrics.json)

配置済みの CLIP-ReID・HMR2・GVHMR は、追加の照合で3モデルとも共通基準に適合した。 [配置済みエンジンの照合](000247-run-i3476-installed-engine-parity.md)

再現入口に、実行コミットの独立checkout、`media-sha256.json` と固定4動画を置いた `clip_027` 作業ディレクトリ、新しい照合JSONの出力先を渡す。後続引数で `--assets-from` とCUDA toolkitの指定を渡せる。共有GPUでは `all` 枠で起動する。 [再現入口](../../runs/run-i3476-tensorrt-install-parity/repro.sh) · [キューの記録](../../runs/run-i3476-tensorrt-install-parity/queue-repro.sh)
