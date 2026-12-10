---
id: run-i3786-ball-registration-acceptance
type: run
task: tennis_scene
sequence: 228
recorded_at: '2026-12-09'
title: 別の実行ルートへの実データ12視点のボール2D登録
issue: 3786
provider: codex
date: '2026-12-09'
status: done
summary_impact: none
config:
  match_id: match_001
  clips: [clip_000, clip_001, clip_033]
  device: cpu
metrics:
  exit_code: 0
  elapsed_seconds: 1325.881
  input_files_verified: 19
  cameras_registered: 12
  camera_frames_registered: 5328
  codex_turns: 0
  output_bytes_allocated: 4264448000
repro:
  commit: dc6f5bea1d8768742f1d7bdaeb1017ef793e8a10
  command: timeout --kill-after=15s 1800s .venv/bin/python knowledge/runs/run-i3786-ball-registration-acceptance/check_registration.py
artifacts:
  run_dir: knowledge/runs/run-i3786-ball-registration-acceptance
parents:
- run-i3786-annotation-runtime-boundary
---

元動画から生成済みの3クリップの入力19ファイルを照合し、保管ディスクの専用ルートに全12視点を登録した。計5,328フレームの登録が完了し、実測1,325.881秒、終了値0だった。モデル設定は `gpt-6.1-sol`・`max`。検証はワーカー起動の前で終了し、Codex呼び出しは0回だった。[コマンドと登録結果](../../runs/run-i3786-ball-registration-acceptance/README.md)

保管ディスクの実測は4.264 GBで、そのうち2.679 GBは資源計測の初期目録だった。この計測を元動画からの再試行時の保存枠に反映する。登録と媒体の来歴を確かめる実験であり、採用条件と研究サマリーの判断を引き継ぐ。学習・TensorBoard計測は対象外だった。
