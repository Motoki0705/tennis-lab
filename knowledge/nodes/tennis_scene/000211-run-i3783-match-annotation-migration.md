---
id: run-i3783-match-annotation-migration
type: run
task: tennis_scene
sequence: 211
recorded_at: '2026-12-08'
title: 試合内のAI注釈と終了原因レビューへの移行照合
issue: 3783
provider: codex
date: '2026-12-08'
status: done
summary_impact: none
config:
  match_id: match_001
  device: cpu
metrics:
  ball_camera_frames: 184912
  ball_usable_camera_frames: 180779
  adopted_events: 620
  excluded_events: 293
  unlabelable_frames: 1885
  composed_points: 69
  web_statistics_cells: 3412
  input_mismatches: 0
repro:
  commit: 31c0d2f9248f20e8f9d2e5f4aa9c354a9e48c2dc
  command: bash knowledge/runs/run-i3783-match-annotation-migration/repro.sh ../parent-3780-issue-3783-primary
artifacts:
  run_dir: knowledge/runs/run-i3783-match-annotation-migration
parents:
- run-i3494-terminal-cause-gt-v2
relations: []
papers: []
tags: []
---

標準pipelineの入力を試合内の配置に切り替え、座標・採否・イベントの意味と集計値を照合した。69クリップのボール2Dとイベント、1件の所有者訂正と37件の人手レビュー、学習分割、選手IDの参照正解を既存の成果から変換した。Web用DBは移行前の固定エクスポートと比較し、終了原因69点と統計3,412セルが一致した。 [比較結果と再現手順](../../runs/run-i3783-match-annotation-migration/README.md)

同じ注釈の移行を検証したため、標準pipelineの精度・モデル採否と公開再構成の評価に関する研究サマリーの判断を維持する。
