---
id: run-i3304-fixed-seven-e2e
type: run
task: tennis_scene
sequence: 196
recorded_at: '2026-12-04'
title: 明治4カメラ固定7本の標準・多視点GPU E2E改善前後比較
issue: 3304
provider: codex
date: '2026-12-03'
status: done
summary_impact: updated
config:
  production_before: 4642dcf62d02dac6e4693ba6ea69aac9a8f00283
  production_after: fa8baeb78aa6550ba4e279cf3d661f33d3961cbc
  dataset: meiji_4cam
  video: video_000
  clip_ids: [clip_027, clip_037, clip_007, clip_030, clip_041, clip_022, clip_035]
  player_models: TensorRT FP16
  after_cpu_workers: 4
  placement: S1+B0
  record_cuda: true
  record_cuda_synchronize: false
  slot_target_seconds: 12600
metrics:
  clips: 7
  frames: 5376
  queue_wall_seconds: 11930.92
  before_standard_wall_seconds: 5966.23
  after_standard_wall_seconds: 4422.98
  before_multiview_wall_seconds: 769.71
  after_multiview_wall_seconds: 679.82
  before_e2e_wall_seconds: 6735.94
  after_e2e_wall_seconds: 5102.81
  e2e_wall_reduction_percent: 24.25
  before_peak_rss_gib: 4.86
  after_peak_rss_gib: 4.39
  before_peak_nvml_vram_gib: 1.89
  after_peak_nvml_vram_gib: 2.13
  triangulation_valid_points: 356790
  triangulation_changed_points: 19598
  triangulation_component_over_1um_points: 0
  triangulation_component_max_um: 0.95367431640625
  triangulation_euclidean_over_1um_points: 5
  triangulation_euclidean_max_um: 1.0728836059570312
  standard_s1_coordinate_max_mm: 0.00416521608015662
  standard_scene_coordinate_max_mm: 0.009260996756285087
  multiview_scene_coordinate_max_mm: 0.0
  compared_array_pairs: 4698
  byte_equal_array_pairs: 4541
  compared_component_pairs: 441
  clip_observation_changed_rows: 10
  clip_observation_max_abs_difference: 2.9802322387695312e-08
repro:
  commit: fa8baeb78aa6550ba4e279cf3d661f33d3961cbc
  branch: codex/parent-3226-issue-3304-primary
  command: .venv/bin/python -B outputs/i3304-retry/e2e.py
artifacts:
  run_dir: knowledge/runs/run-i3304-fixed-seven-e2e
  report: knowledge/runs/run-i3304-fixed-seven-e2e/README.md
  execution: knowledge/runs/run-i3304-fixed-seven-e2e/execution.json
  performance: knowledge/runs/run-i3304-fixed-seven-e2e/performance-summary.json
  triangulation: knowledge/runs/run-i3304-fixed-seven-e2e/triangulation-ulp.json
  span_decomposition: knowledge/runs/run-i3304-fixed-seven-e2e/span-decomposition.json
  array_comparison: knowledge/runs/run-i3304-fixed-seven-e2e/artifact-comparison.json
  output_dir: outputs/i3304-retry
  log: .training_queue/logs/0-8203670573853308146_2026-12-03T20-23-46-146691853Z_1308369_i3304-fixed-seven-e2e.log
parents:
- run-i3228-scene-timing
- run-i2363-trt-player-video
relations: []
papers: []
tags: [gpu, tensorrt, scheduling, equivalence]
---

明治4カメラの固定7本で標準と多視点のCLIを排他GPU枠で計測し、E2E wallは6,735.94秒から5,102.81秒に短縮した。改善後はC1の模擬2,949.56秒より2,153.24秒長かった。 [実行条件・計時・性能差の内訳](../../runs/run-i3304-fixed-seven-e2e/README.md)

標準の選手三角測量は合格。有効356,790点で座標成分の最大絶対差は0.953674 µm、有効mask・inlier・棄却理由・選手ID・割当は全件一致した。ユークリッド距離は最大1.072884 µmで、5点が1 µmを超えた。8〜10 mのfloat32座標では1 ULPが約0.954 µmで、複数成分の保存時の丸めが重なると3D距離が1 µmを超えうる。2026-12-04に人間が丸めの差として受け入れ、許容差1 µmを各座標成分に適用すると決めた。 [人間の判断](https://github.com/Motoki0705/tennis-lab/issues/3226#全体方針合意事項) · [座標とULP比](../../runs/run-i3304-fixed-seven-e2e/triangulation-ulp.json)

下流の座標差は標準S1で最大0.004165 mm、標準sceneで最大0.009261 mm。多視点の最終ストアと書き出しの配列は全1,184組がバイト一致した。CLIP-ReIDの観測埋め込みの差は10行、最大絶対差2.98e-8。追跡・選別・対応付けのIDと割当は完全一致した。441組すべてで実装指紋や依存参照などに由来する識別値の差があった。 [配列と識別値の比較](../../runs/run-i3304-fixed-seven-e2e/README.md#成果物の同値性と識別値)
