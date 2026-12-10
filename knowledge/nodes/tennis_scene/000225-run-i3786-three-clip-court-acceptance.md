---
id: run-i3786-three-clip-court-acceptance
type: run
task: tennis_scene
sequence: 225
recorded_at: '2026-12-09'
title: 3クリップでの共有コートと独立ドリフトのCPU照合
issue: 3786
provider: codex
date: '2026-12-09'
status: done
summary_impact: none
config:
  match_id: match_001
  clips: [clip_000, clip_001, clip_033]
  device: cpu
  workers: 4
metrics:
  exit_code: 0
  elapsed_seconds: 440.321
  common_cameras_accepted: 4
  camera_clip_pairs_accepted: 12
  drift_ok: 6
  drift_warnings: 6
  drift_failed: 0
  max_measured_displacement_px: 6.326345945246876
repro:
  commit: 906d7cd1b83a6313aeee9d83005fb5b1a23a8f96
  command: timeout --kill-after=15s 900s .venv/bin/python knowledge/runs/run-i3786-three-clip-court-acceptance/check_court.py
artifacts:
  run_dir: knowledge/runs/run-i3786-three-clip-court-acceptance
parents:
- run-i3786-match-entry-court-seeds
- run-i3786-shared-court-drift-cancelled
---

直前の実行で生成済みの媒体と候補をチェックサムで照合し、別の出力先で共有コートと独立ドリフトを準備した。4カメラの共有コートが採用された。独立ドリフトの子プロセスを `spawn` で起動し、カメラ・クリップごとに現行の試合と同じ5フレームを計測した。試合入口と同じ `warn` ポリシーで12組すべてを使用できた。最大の観測変位は6.326 pxだった。[実行とクリップ別の結果](../../runs/run-i3786-three-clip-court-acceptance/README.md)

入力は生成済み媒体と候補のため、元動画からの試合生成は別の実行で検証する。現行の共有コート採用条件と研究サマリーの判断を引き継ぐ。CPUの工程であり、学習・TensorBoardとCodex呼び出しは対象外だった。
