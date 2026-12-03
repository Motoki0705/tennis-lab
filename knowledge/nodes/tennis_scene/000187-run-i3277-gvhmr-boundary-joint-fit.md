---
id: run-i3277-gvhmr-boundary-joint-fit
type: run
task: tennis_scene
sequence: 187
recorded_at: '2026-12-03'
title: GVHMR境界保持行を既存区間と同時に配置
issue: [3277, 3308]
provider: codex
date: '2026-12-03'
status: done
summary_impact: none
config:
  experiment_id: E004
  hypothesis: H003
  benchmark: multiview-v6
  split: val
  evaluation_manifest: run-i2743-player-motion-d0
  decision_rule: meiji_player_gap_heading_v1
  placement_overrides:
    gvhmr_boundary_hold: true
metrics:
  val_clips: 11
  mesh_coverage_pct: 99.71138
  mesh_gain_pp: 0.04673
  mesh_gain_ci95_pp: [0.01729, 0.07476]
  missing_episodes: 31
  missing_episodes_delta_ci95: [-27, -4]
  severe_135_frames: 23
  severe_135_delta_ci95_frames: [0, 3]
  new_missing_fixed_points: 276
  new_missing_fixed_points_ci95: [0, 828]
  retained_endpoint_mesh_frames: 22
  newly_missing_mesh_frames: 6
  eligible: false
repro:
  commit: fc8411715f2ed1eedbbe41b8f1ee80c234811732
  evaluation_commit: 9bdf7f649946b5942475cb6eb52db7cb39ac7c28
  baseline_commit: 0bc1cec7d843ad0b8a50dd12adebf127dd4b0989
artifacts:
  run_dir: knowledge/runs/run-i3277-gvhmr-boundary-joint-fit
  output_dir: .worktree-outputs/parent-3277-issue-3308-e004/e004/validation-fc8411715
parents:
- run-i2743-player-motion-d0
relations:
- to: run-meiji-player-motion-ablation
  rel: related
  note: v5 の後段 SMPL 補完の見送りを受け、v6 の保存端点と有効な観測から上流で身体を配置した。
papers: []
tags:
- meiji_4cam
- body_placement
---

## 比較条件

multiview-v6 を D0 評価manifest の validation 11 clip で CPU 再生し、公開版と照合済みの基準に対して、固定評価commitで採点した。差の95%区間は clip 単位のペア付き bootstrap 1万回、seed 2855。 [評価の固定条件](https://github.com/Motoki0705/tennis-lab/issues/3277) · [D0 評価manifest](../../runs/run-i2743-player-motion-d0/evaluation-manifest.json)

GVHMR の保存範囲の1 frame外にあり、採用済みの T2 観測と正の配置重みを持つ関節が5点以上ある行で、所属する身体区間を一意に決められるときに端点の姿勢を保持した。保持行を元の区間の時系列 fit と選手の scale 推定に含め、全行に基準と同じ速度・再投影ゲートを適用した。 [E004 の手順](../../research/meiji-player-gap-heading/experiments/E004.md#変更と実行条件) · [配置の差分](../../runs/run-i3277-gvhmr-boundary-joint-fit/placement-source.patch)

## 観測

| 指標 | 基準 | E004 | 候補−基準［95%区間］ |
|---|---:|---:|---:|
| mesh 可用率 | 99.66465% | 99.71138% | +0.04673 pp [+0.01729, +0.07476] |
| 消失区間 | 46 | 31 | −15 [−27, −4] |
| 強い参照との差が135°以上 | 22 | 23 | +1 [0, +3] |
| heading P95（clip 平均） | 17.00394° | 17.00392° | −0.000014° [−0.000066, +0.000020] |
| 新規固定点欠測 | 0 | 276 | +276 [0, +828] |

端点を保持した22行は全件ゲートを通り、強い参照のある12行の heading 差は最大15.98°だった。別の区間内の1行も回収した。clip_012 P3 では保持対象外の既存 mesh 6行が再投影で新たに棄却され、別の1行が新たに135°以上になった。採否規則は135°以上の件数と新規固定点欠測の非劣性を満たさず `eligible=false`。 [採点 JSON](../../runs/run-i3277-gvhmr-boundary-joint-fit/report.json) · [行単位の品質](../../runs/run-i3277-gvhmr-boundary-joint-fit/frame-quality.json) · [親の判断](../../research/meiji-player-gap-heading/experiments/E004.md#親の判断2026-12-03)

## 解釈

端点の姿勢は欠落行の配置に使えた。保持行を既存の fit に含めると、既存行も動いて悪化することを確認した。β・scale・時間正則化それぞれの寄与は未計測。E007 では既存 fit と scale を固定したまま同じ22行を回収し、対象外は基準とバイト一致した。その方式を含む G90F45 が採用されたため、E004 単独の棄却で要約は変わらない。 [E007](../../research/meiji-player-gap-heading/experiments/E007.md) · [G90F45](000190-run-i3277-gvhmr-local-refit-g90f45.md)

元の NPZ は `artifacts.output_dir` にあり、所在地と SHA-256 は実行時の一覧にある。基準と候補の receipt、実行スクリプト、採点と品質集計を保存した。計測は CPU replay と採点で、TensorBoard は対象外。 [出力 SHA-256](../../runs/run-i3277-gvhmr-boundary-joint-fit/output-sha256.txt) · [実行スクリプト](../../runs/run-i3277-gvhmr-boundary-joint-fit/run_validation.sh)
