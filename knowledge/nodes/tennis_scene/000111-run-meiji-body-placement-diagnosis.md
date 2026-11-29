---
id: run-meiji-body-placement-diagnosis
type: run
task: tennis_scene
sequence: 111
recorded_at: '2026-11-29'
title: Meiji 4カメラの固定入力で身体配置の欠測と回転を診断
issue: 2742
provider: codex
date: '2026-11-29'
status: done
summary_impact: none
config:
  benchmark: meiji_4cam/multiview-v5
  placement: saved_config_s0_cpu
metrics:
  saved_times: 46228
  saved_all_four_mesh_valid_times: 41949
  saved_mesh_missing_times: 4279
  saved_solver_failed_times: 1006
  pilot_cpu_seconds: 16.627617199
  pilot_max_position_delta_m: 0.000004672411107365134
  replay_clips: 69
  replay_cpu_seconds: 2171.954906067
  replay_all_four_mesh_valid_times: 41948
  replay_mesh_mask_differences: 2
  final_root_min_45_deg_rows: 95
repro:
  commit: 3f81fda3a8c7055cfe440226a5e155e47cf00cda
  command: bash knowledge/runs/run-meiji-body-placement-diagnosis/repro.sh run IMPLEMENTATION_CHECKOUT BENCHMARKS ORIGINAL_RECORDING BODY_MODELS NEW_OUTPUT
artifacts:
  run_dir: knowledge/runs/run-meiji-body-placement-diagnosis
parents:
- run-meiji-multiview-scene
---

4カメラの人物・身体入力を元の再構成に固定しました。保存版69本の欠測4,279時刻と段階別件数が報告値と一致しました。全69本のCPU replayではroot・heading maskと理由コードが一致し、40pxゲートを跨いだ2行でmesh maskが変わりました。clip_016の1,006フレーム連続のsolver棄却も再現しました。

最終rootの45°以上の隣接変化は95行あり、81行でGVHMR root段階に急変が見つかりました。[実行記録](../../runs/run-meiji-body-placement-diagnosis/README.md) にデータの固定方法、段階別分類、旋回・スイング候補と動画を記録しました。方式比較と採否判断は次の段階にあり、標準pipelineに関するsummaryの判断は維持します。
