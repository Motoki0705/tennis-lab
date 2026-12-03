---
id: run-event-vlm-input-grid
type: run
task: event_vlm
sequence: 1
recorded_at: '2026-12-02'
title: 明治multiview-v4上の指定4 VLM入力仕様と視覚token格子
issue: 3134
provider: codex
date: '2026-12-02'
status: done
summary_impact: none
config:
  benchmark: meiji_4cam/multiview-v4
  split: train
  clip_id: video_000/clip_000
  event_id: e001
  window_seconds: [1, 2, 4]
  input_fps: [2, 4, 8, 15]
  short_edge_pixels: [null, 448, 720]
  view_layouts: [cam0, cam0_cam1, four_videos, tile_2x2]
metrics:
  processed_video_cases: 576
  processor_rejections: 0
  over_context_cases: 0
  two_image_successes: 4
  min_visual_tokens: 306
  max_visual_tokens: 159600
repro:
  commit: 856442084856fd86df15cbc82741cbcce281a696
  command: bash knowledge/runs/run-event-vlm-input-grid/repro.sh
artifacts:
  run_dir: knowledge/runs/run-event-vlm-input-grid
  log: knowledge/runs/run-event-vlm-input-grid/execution.txt
---

## 考察 / Findings

明治multiview-v4の同期4視点・1注釈イベントを使い、親 #2750 §6.1 の指定4モデルに
各144条件の動画入力を与えた。実processorが返す格子と展開済み `input_ids` を照合し、
全576件で視覚tokenを計測できた。別に2画像入力と、実RGBを伴う最終assistantの教師範囲、
テキストのみのCPT文書区切りを4モデルで確認した。
[仕様表・試算・比較条件](../../runs/run-event-vlm-input-grid/README.md) · [計測JSON](../../runs/run-event-vlm-input-grid/measurements.json)

2秒・4 FPS・短辺448では、4動画の個別入力が4,896〜5,600視覚token、2×2タイルが
1,224〜1,400視覚tokenだった。タイルの各視点の短辺は224画素。画素数の差も含めて
視認性を比較する必要がある。既定解像度・4動画ではM1が最大159,600視覚tokenまで増え、
M2・M3・M4は時間と画素をまとめたprocessor側の制約により最大50,880視覚tokenだった。
入力長を延ばした際の勾配計算の資源と精度は未測定。採用モデルと採用窓の判断は親Issueで
行うため、研究サマリーの判断は維持する。
