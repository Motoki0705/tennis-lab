---
id: run-i3786-shared-court-drift-cancelled
type: run
task: tennis_scene
sequence: 224
recorded_at: '2026-12-09'
title: 共有コートの独立ドリフト計測の停止とOpenCVのfork再現
issue: 3786
provider: codex
date: '2026-12-08'
status: failed
summary_impact: none
config:
  match_id: match_001
  clips: [clip_000, clip_001, clip_033]
  device: cpu
  workers: 4
metrics:
  common_cameras_accepted: 4
  embedded_unobservable_pairs: 7
  embedded_unobservable_pairs_matching_reference: 7
  job_exit_code: 143
  observed_job_seconds: 31598.802
  fork_warm_probe_exit_code: 124
  spawn_warm_probe_exit_code: 0
repro:
  commit: f2ab8430c9f4fb5aead238867620e0d4959c1fd9
  command: timeout --kill-after=1s 8s .venv/bin/python knowledge/runs/run-i3786-shared-court-drift-cancelled/fork_probe.py fork warm
artifacts:
  run_dir: knowledge/runs/run-i3786-shared-court-drift-cancelled
parents:
- run-i3786-match-entry-court-seeds
---

生成済みの3クリップの媒体と候補をチェックサムで照合し、別の作業用ディレクトリで共有コートを当てはめた。4カメラで共通の行列が採用された。埋め込み診断の7組で白線の位置変化を測り切れなかった。現行の `match_001` でも同じカメラとフレームの7組に `drift_unobservable` が記録されていた。独立ドリフトでは4カメラのワーカー起動直後に出力が止まり、マシン停止で終了値143となった。[観測と再現コマンド](../../runs/run-i3786-shared-court-drift-cancelled/README.md)

1920×1080のRGB変換を実行した親から `fork` した子が、`cv2.setNumThreads(1)` で同じ停止を再現した。8秒で打ち切り、終了値124だった。色変換を省いた `fork` と、色変換後の `spawn` はそれぞれ終了値0だった。

共有コートの採用済みモデルと推定条件の判断を引き継ぐ。計測はCPUのみで、学習・TensorBoardは対象外だった。
