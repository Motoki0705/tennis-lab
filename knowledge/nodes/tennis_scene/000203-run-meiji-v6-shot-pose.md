---
id: run-meiji-v6-shot-pose
type: run
task: tennis_scene
sequence: 203
recorded_at: '2026-12-05'
title: 明治 V6 のショット種類別姿勢特徴と推定品質
issue: 3612
provider: codex
date: '2026-12-05'
status: done
summary_impact: none
config:
  feature_study: v6_shot_pose_exploration.v1
  proposed_definition: shot_pose.v1
  analytics_mode: reviewed_sequence
  sequence_rules: bounded_single_point
  analytics_code_commit: af34f454dc04741bbc5f25ab0337b3fe4043c244
  v6_manifest_sha256: 24d1c297f9a5e37a9eee461264036a31f0029fc4b1dbbc68bc3993c6a401c955
  outcome_gt_sha256: 897388b61f9dfcf609222979d429e2a6bf63e7973543ce8631ccbeab5723c654
metrics:
  clips: 69
  contacts: 330
  contact_counts: {success: 170, miss: 17, unknown: 143}
  v1_trunk_lean_available: 300
  v1_knee_flexion_available: 265
  overlay_stills: 12
  overlay_videos: 2
repro:
  commit: b57f6bd96102d527ea4a585b62e1c7151e93f21c
  command: bash knowledge/runs/run-meiji-v6-shot-pose/repro.sh measure
artifacts:
  run_dir: knowledge/runs/run-meiji-v6-shot-pose
  output_dir: outputs/shot-pose-research
parents:
- run-i3113-meiji-v6-quality-audit
relations: []
papers: []
tags: []
---

## 考察 / Findings

明治4カメラ V6 の69クリップで、330打球の打点前後から8種類の特徴を抽出した。打点の時刻幅と複数視点の観測を確認すると、体幹の傾きは300打球、両膝の曲がりは265打球で `shot_pose.v1` の候補条件を満たした。ボールと腰の水平距離は打点時刻の幅だけで変化量の中央値が0.70 mになり、肩回転速度のピークは全候補時刻で算出できたのが57打球だった。

ラリー打球の成功144本とミス17本を確認した。フォアハンドの体幹傾斜は成功96本とミス6本の中央値が16.0°と22.3°で、四分位範囲は11.7–24.2°と15.2–22.7°だった。この一試合の観測では分布が重なり、ミス種別・選手・打点条件ごとの関係は未確定。

V6の再構成品質と `bounded_single_point` の現行判断は維持する。ここでの採否は試合分析用の特徴候補に限る。定義、種類別集計、カメラ映像への重ね合わせの再現、analytics・APIの案を[実行記録](../../runs/run-meiji-v6-shot-pose/README.md)に残した。
