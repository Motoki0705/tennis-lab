---
id: run-i3228-scene-timing
type: run
task: tennis_scene
sequence: 178
recorded_at: '2026-12-03'
title: 明治4カメラのCPU実測とGPU時間の概算による重ね合わせの評価
issue: 3228
provider: codex
date: '2026-12-02'
status: done
summary_impact: updated
config:
  production_revision: d396f0a9f4d2da158f4450a0c2c4f13fbbf44a5c
  dataset: meiji_4cam
  video: video_000
  clip_ids: [clip_007, clip_022, clip_027, clip_030, clip_035, clip_037, clip_041]
  players_per_side: 2
  cpu_threads_per_library: 2
  scaling_threads_per_worker: 1
  cuda_visible_devices: ''
  placement: S1+B0
metrics:
  clips_measured: 7
  frames_measured: 5376
  video_id_linking_clips: 69
  cuda_initializations: 0
  gpu_queue_submissions: 0
  native_profile_samples: 24166
  standard_triangulation_wall_seconds: 845.09
  standard_triangulation_thread_cpu_seconds: 842.88
  estimated_standard_gpu_kernel_seconds: 2759.0
  estimated_chained_gpu_kernel_seconds: 2794.68
  simulated_chained_serial_seconds: 6203.63
  simulated_chained_4worker_prefetch_async_seconds: 2949.56
  simulated_chained_uncovered_triangulation_seconds: 109.29
  simulated_chained_uncovered_multiview_placement_seconds: 120.80
  simulated_chained_uncovered_multiview_export_seconds: 62.87
  triangulation_analytic_jacobian_thread_cpu_reduction_percent: 18.1
repro:
  commit: d396f0a9f4d2da158f4450a0c2c4f13fbbf44a5c
artifacts:
  run_dir: knowledge/runs/run-i3228-scene-timing
  report: knowledge/runs/run-i3228-scene-timing/report.md
  measured_cpu: knowledge/runs/run-i3228-scene-timing/cpu-results.json
  archival_gpu_estimates: knowledge/runs/run-i3228-scene-timing/gpu-estimates.json
  native_profiles_summary: knowledge/runs/run-i3228-scene-timing/profiles.json
  simulated_schedules: knowledge/runs/run-i3228-scene-timing/schedule-results.json
  output_dir: outputs/i3228-cpu
parents:
- run-i2363-trt-player-video
- run-i2444-multiview-pose-probe
relations: []
papers: []
tags:
- cpu-only
- profiling
- scheduling
---

## 考察

CPUのみで固定7本のノード、モデル前後、永続化を計測した。GPU時間は#2336・#2335・#2355の既存記録から概算し、i2363の同期付き代表clipで照合した。標準に多視点を続ける経路は、4 CPUワーカーの先読みと非同期転送で、逐次模擬6,204秒から2,950秒へ縮む。4ワーカーの模擬後も、多視点S1配置121秒、標準の三角測量109秒、多視点export63秒がGPUカーネルと重ならない。実機のE2E検証は後続で行う。 [依存・模擬の順位表・実装案](../../runs/run-i3228-scene-timing/report.md)

三角測量は8プロセスで、実データ区間のwallが42.31→13.46秒。並列数を変えた出力配列は一致した。解析ヤコビアン試作は16フレームで主スレッドCPUが18.1%減り、座標に最大0.27 µmの差が出た。repo側Pythonの割合は5.0%で、同じ演算を保つ言語置換の上限は約42 CPU秒。並行実行と数値置換は異なる受入条件を決めて比較する。 [CPU実測と保存済み出力との照合](../../runs/run-i3228-scene-timing/cpu-results.json) · [関数別の内訳](../../runs/run-i3228-scene-timing/profiles.json)
