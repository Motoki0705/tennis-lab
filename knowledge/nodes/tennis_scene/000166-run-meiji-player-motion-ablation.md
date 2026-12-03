---
id: run-meiji-player-motion-ablation
type: run
task: tennis_scene
sequence: 166
recorded_at: '2026-12-01'
title: 明治4カメラの人物heading平滑化とSMPL欠落補完の比較
issue: [2743, 2855]
provider: codex
date: '2026-11-30'
status: done
summary_impact: updated
config:
  benchmark: meiji_4cam/multiview-v5
  splits: [val, test]
  seed: 2743
  bootstrap_seed: 2855
  bootstrap_replicates: 10000
  configurations: [E0, E1, E2, E4, E5, E6]
metrics:
  val_clips: 11
  test_clips: 11
  test_E5_mesh_gain_pp: 0.1759628154050465
  test_E5_mesh_gain_ci95_pp: [0.023668032786885247, 0.34853265946374373]
  test_E5_new_mesh_frames: 53
  test_E5_mesh_gate_pass_frames: 1
  test_E5_passed_preregistered_conditions: true
repro:
  commit: 4004ac4acaf086a8511c62695fb6c29200720387
artifacts:
  run_dir: knowledge/runs/run-meiji-player-motion-ablation
  output_dir: .worktree-outputs/parent-2743-issue-2855-primary/validation-2855
parents:
- run-i2743-player-motion-d0
relations: []
papers: []
tags:
- meiji_4cam
- player_motion
- scene_result
---

## 考察 / Findings

V6は現行の向きA0と補完なしC0を採用する。E1はheading・ターンの非劣性条件を超え、E2は主指標の改善が確認できず、testではターンのピーク差も許容上限を超えた。E4・E5は段階的な比較で確認した。E5は事前登録条件を満たしたが、testのmesh可用率は+0.176 pp、現行mesh gate相当の通過は補完53 frame中1 frameだった。V6への後段補正の導入は見送るという人間の判断をsummaryへ反映した。[比較結果・限界](../../runs/run-meiji-player-motion-ablation/README.md) · [人間の方針](https://github.com/Motoki0705/tennis-lab/issues/2743#issuecomment-7303330909)

幾何参照は独立GTに相当せず、人工欠落からの復元は元推定との一致度を評価する。B1は将来の改善候補に移し、同期4視点とE0・E5・E6のvalidation比較動画8本を研究証拠として保存した。[再現手順](../../runs/run-meiji-player-motion-ablation/repro.md) · [動画目録](../../runs/run-meiji-player-motion-ablation/videos.md)

標準pipelineとV6ビルダーのキャッシュキーを保つため、E6公開の実験commitを記録PRでrevertした。E6は固定testと同じ歴史的checkoutで再現できる。[ソース照合と実行版](../../runs/run-meiji-player-motion-ablation/repro.md)
