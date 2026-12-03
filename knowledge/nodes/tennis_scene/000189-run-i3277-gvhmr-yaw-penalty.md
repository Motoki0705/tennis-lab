---
id: run-i3277-gvhmr-yaw-penalty
type: run
task: tennis_scene
sequence: 189
recorded_at: '2026-12-03'
title: 身体区間全体の配置にGVHMRからの補正yawの罰則を追加
issue: [3277, 3308]
provider: codex
date: '2026-12-03'
status: done
summary_impact: none
config:
  experiment_id: E013
  hypothesis: H012
  benchmark: multiview-v6
  split: val
  evaluation_manifest: run-i2743-player-motion-d0
  decision_rule: meiji_player_gap_heading_v1
  preregistration_commit: 13d489103bc657ac73f0aaa57d6a16a9502dca0c
  shared_placement_overrides:
    exclude_single_outlier_view: true
    outlier_view_heading_window_frames: 8
    outlier_view_heading_max_deg: 45
    gvhmr_boundary_hold: fixed_endpoint
    gvhmr_yaw_deviation_sigma_deg: 10
  gvhmr_yaw_deviation_max_deg: [45, 60, 90]
metrics:
  val_clips: 11
  baseline_severe_135_frames: 22
  T45: {mesh_gain_pp: 0.20341, missing_episodes: 15, severe_135_frames: 15, new_missing_fixed_points: 801, eligible: false}
  T60: {mesh_gain_pp: 0.21715, missing_episodes: 15, severe_135_frames: 15, new_missing_fixed_points: 633, eligible: false}
  T90: {mesh_gain_pp: 0.21990, missing_episodes: 16, severe_135_frames: 17, new_missing_fixed_points: 456, eligible: false}
repro:
  commit: 1468a21baaa3c954358662987a00b48fae6a2e0e
  evaluation_commit: 9bdf7f649946b5942475cb6eb52db7cb39ac7c28
  start_commit: 849cdea7e6d973dab28ce6278d59cf8aaeead43b
artifacts:
  run_dir: knowledge/runs/run-i3277-gvhmr-yaw-penalty
  output_dir: .worktree-outputs/parent-3277-issue-3308-e013/e013/validation.ewrTeQ
  quality_dir: .worktree-outputs/parent-3277-issue-3308-e013/e013/analysis.vDLeLN
parents:
- run-i2743-player-motion-d0
relations:
- to: run-i3277-reference-signed-heading-flip
  rel: related
  note: E012 の映像確認で得た配置後の mesh と保存 GVHMR の向きの差を仮説 H012 に用いた。
papers: []
tags:
- meiji_4cam
- body_placement
- heading
---

## 比較条件

公開版と照合済みの E002 の基準を採点の対照とし、E008（E005 と E007 の組み合わせ）を実装の起点とした。multiview-v6、D0 評価manifest の validation 11 clip を CPU 再生。固定規則の差の95%区間は clip 単位のペア付き bootstrap 1万回、seed 2855。 [固定条件](https://github.com/Motoki0705/tennis-lab/issues/3277) · [D0 評価manifest](../../runs/run-i2743-player-motion-d0/evaluation-manifest.json)

身体区間全体の fit に、保存 GVHMR からの補正 yaw の円周主値の絶対値が閾値を超えた分を罰する残差を加えた。閾値45°・60°・90°、σ 10°の3設定を事前登録した。罰則を無効にした設定は、E011 で再現した E008 の NPZ 11本とバイト一致した。 [事前登録した設定](../../runs/run-i3277-gvhmr-yaw-penalty/preregistered-configs.json) · [無効対照の照合](../../runs/run-i3277-gvhmr-yaw-penalty/disabled/parity.txt)

## 観測

基準は mesh 可用率99.66465%、消失46区間、強い参照との差が135°以上22行、heading P95（clip 平均）17.00394°、新規固定点欠測0。以下の差は採点の基準比。最後の列だけ E008 比。

| 設定 | mesh 可用率の差（pp） | 消失区間 | 135°以上の行（差と95%区間） | 新規固定点欠測［95%区間］ | 新規 mesh 棄却 |
|---|---:|---:|---:|---:|---:|
| T45 | +0.203 | 15 | 15（−7 [−19, +2]） | 801 [0, 1998] | 16行 |
| T60 | +0.217 | 15 | 15（−7 [−19, +2]） | 633 [0, 1584] | 11行 |
| T90 | +0.220 | 16 | 17（−5 [−14, +2]） | 456 [0, 1164] | 10行 |

3設定とも135°以上の行数と新規固定点欠測で非劣性を満たさず `eligible=false`。映像で mesh の誤りを確認した R02・R22 の11行中7〜8行は135°未満になり、映像で参照の誤りを確認した9区間では10°を超える変化は0行。一方、全設定で対象外の clip_012 P3 f784 が78.1°から144.9〜149.6°へ動き、135°を超えた。ゲート境界では再投影残差40 px超過が新たに生じた。 [T45 の採点](../../runs/run-i3277-gvhmr-yaw-penalty/T45/report.json) · [T60 の採点](../../runs/run-i3277-gvhmr-yaw-penalty/T60/report.json) · [T90 の採点](../../runs/run-i3277-gvhmr-yaw-penalty/T90/report.json) · [親の確認](../../research/meiji-player-gap-heading/experiments/E013.md#親の確認)

## 解釈

保存 GVHMR 側へ向きを寄せることで、一部の反転を解消した。区間全体の fit では、罰則が掛かると周辺行の配置も変わった。補正が45〜60°の clip_029 P6 には、mesh を GVHMR 側へ寄せることで強い参照との差が悪化した例がある。この条件での区間一括の罰則は不採用。G90F45 では変更を局所区間に閉じ、ゲートに通る区間だけを採用した。E013 単独の棄却で標準 pipeline の要約は変わらない。 [E013 の解釈](../../research/meiji-player-gap-heading/experiments/E013.md#解釈) · [G90F45](000190-run-i3277-gvhmr-local-refit-g90f45.md)

実行時の設定、コマンド、採点と receipt を保存した。配置の差分は固定評価commitから候補までの `src/` に限って記録した。NPZ は `artifacts.output_dir` にあり、ファイル名と SHA-256 は出力一覧と receipt を参照。計測は CPU replay と採点で、TensorBoard は対象外。 [実行スクリプト](../../runs/run-i3277-gvhmr-yaw-penalty/run-validation.sh) · [配置の差分](../../runs/run-i3277-gvhmr-yaw-penalty/placement-source.patch) · [出力 SHA-256](../../runs/run-i3277-gvhmr-yaw-penalty/output-sha256.txt)
