---
id: run-i3277-single-view-exclusion-refit
type: run
task: tennis_scene
sequence: 186
recorded_at: '2026-12-03'
title: 単独外れ視点を除外したフレーム単位の身体再配置
issue: [3277, 3308]
provider: codex
date: '2026-12-03'
status: done
summary_impact: none
config:
  experiment_id: E003
  hypothesis: H002
  benchmark: multiview-v6
  split: val
  evaluation_manifest: run-i2743-player-motion-d0
  decision_rule: meiji_player_gap_heading_v1
  placement_overrides:
    solver_method: whole_then_view_refit
metrics:
  val_clips: 11
  mesh_coverage_pct: 99.85706
  mesh_gain_pp: 0.19241
  mesh_gain_ci95_pp: [0.09381, 0.33841]
  missing_episodes: 32
  missing_episodes_delta_ci95: [-23, -6]
  severe_135_frames: 22
  heading_p95_deg: 17.00394
  eligible: true
  recovered_mesh_frames: 70
  recovered_heading_gap_ge90_frames: 4
  new_adjacent_yaw_jump_ge135_edges: 3
repro:
  commit: 8a2ff8bef2893592bc287a03b970b0c8662907c6
  evaluation_commit: 9bdf7f649946b5942475cb6eb52db7cb39ac7c28
  baseline_commit: 0bc1cec7d843ad0b8a50dd12adebf127dd4b0989
artifacts:
  run_dir: knowledge/runs/run-i3277-single-view-exclusion-refit
  output_dir: .worktree-outputs/parent-3277-issue-3308-e003/e003/validation-qIHTIZyt
parents:
- run-i2743-player-motion-d0
relations: []
papers: []
tags:
- meiji_4cam
- body_placement
---

## 比較条件

multiview-v6 の保存観測と D0 評価manifest の validation 11 clip を使い、公開版と照合済みの基準再生に対して CPU で採点した。評価commitは frontmatter の `evaluation_commit`、差の95%区間は clip 単位のペア付き bootstrap 1万回、seed 2855。 [評価の固定条件](https://github.com/Motoki0705/tennis-lab/issues/3277) · [D0 評価manifest](../../runs/run-i2743-player-motion-d0/evaluation-manifest.json)

胴体の再投影残差が40 pxを超えた視点が1台で、残りに胴体を支持する視点が2台以上あり、root と向きが有効な行を対象とした。その視点を除いて関節を三角測量し直し、元の scale と GVHMR 姿勢を固定して、その行の yaw と平行移動を再推定した。残りの視点の最大残差が40 px以下かつ元の残差以下で、速度ゲート12 m/sを通った行だけを置き換えた。 [E003 の手順](../../research/meiji-player-gap-heading/experiments/E003.md) · [配置の差分](../../runs/run-i3277-single-view-exclusion-refit/placement-source.patch)

## 観測

| 指標 | 基準 | E003 | 候補−基準［95%区間］ |
|---|---:|---:|---:|
| mesh 可用率 | 99.66465% | 99.85706% | +0.19241 pp [+0.09381, +0.33841] |
| 消失区間 | 46 | 32 | −14 [−23, −6] |
| 強い参照との差が135°以上 | 22 | 22 | 0 [0, 0] |
| heading P95（clip 平均） | 17.00394° | 17.00394° | 0 [0, 0] |

副指標は差0で、固定規則は `eligible=true`。82行で再配置を試し、70行を回収した。その70行の残りの視点の最大胴体残差の中央値は、ゲートだけを変えた E002 の17.73 pxから11.03 pxに下がった。隣接行と135°以上異なる yaw の辺が新たに3件できた。親の回収品質確認では、前後±15 frame以内の基準の向きと90°以上食い違う行が4件あった。参照がある55行で90°以上ずれたのは回収行で6件、前後±10 frameの基準行の誤差の中央値で2件だった。 [採点 JSON](../../runs/run-i3277-single-view-exclusion-refit/report.json) · [回収品質の集計](../../runs/run-i3277-single-view-exclusion-refit/frame-quality.json) · [親の品質確認](../../research/meiji-player-gap-heading/experiments/E003.md#回収した-frame-の品質)

## 解釈

前後の向きとの90°以上の食い違いを0件とする品質条件を満たさず、親は不採用とした。単一フレームの fit で区間の時間正則化が働かず、少数視点の胴体関節では yaw の拘束が弱くなった可能性がある。二つの要因の寄与は未分離。採用した G90F45 は E005 の時間的な一貫性を条件に外れ視点をゲートから除く方式を含むため、E003 の棄却は標準 pipeline の要約を変えない。 [親の判断](../../research/meiji-player-gap-heading/experiments/E003.md#解釈) · [G90F45](000190-run-i3277-gvhmr-local-refit-g90f45.md)

実行時の基準・候補のスクリプトと採点報告を保存した。NPZ は `artifacts.output_dir` の各 replay ディレクトリにあり、ファイル名と SHA-256 は receipt に記録されている。計測は CPU replay と採点で、TensorBoard は対象外。 [基準の実行](../../runs/run-i3277-single-view-exclusion-refit/replay-baseline.sh) · [候補の実行と採点](../../runs/run-i3277-single-view-exclusion-refit/replay-candidate-and-score.sh) · [候補 receipt](../../runs/run-i3277-single-view-exclusion-refit/candidate/receipt.json)
