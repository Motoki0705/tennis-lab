---
id: run-meiji-contact-form
type: run
task: tennis_scene
sequence: 249
recorded_at: '2026-12-24'
title: 打点の位置と腰の速さをカメラの組どうしで検証（contact_form.v1）
issue: 4999
provider: claude
date: '2026-12-24'
status: done
summary_impact: none
config:
  definition: contact_form.v1
  contact_source: s4_geometry.v6
  camera_splits: [[0-1, 2-3], [0-2, 1-3], [0-3, 1-2]]
  match_manifest_sha256: d2814e8bcf0b7918a311b9922df2e884783fad0b1f136127a6615d3ebe948e2d
metrics:
  clips: 69
  contacts: 326
  forehand_rank_correlation_min: {front_m: 0.7, side_m: 0.86, speed_mps: 0.68, trunk_lean_deg: 0.75, knee_flexion_deg: 0.41}
  forehand_median_abs_difference_max: {front_m: 0.126, side_m: 0.075, speed_mps: 0.38, trunk_lean_deg: 4.2, knee_flexion_deg: 15.163}
  serve_speed_rank_correlation: [0.5, -0.02, 0.56]
  volley_speed_rank_correlation: [0.95, 0.61, 0.95]
repro:
  command: bash knowledge/runs/run-meiji-contact-form/repro.sh
artifacts:
  run_dir: knowledge/runs/run-meiji-contact-form
parents:
- run-meiji-v6-shot-pose
relations: []
papers: []
tags: []
---

## 考察 / Findings

選手に見せるフォームの指標を選ぶため、4台のカメラを重ならない2台ずつに分けて同じ326打球を別々に復元し、12指標の一致を調べた。フォアハンド153打球では、打点の前後・左右と腰の速さの順位相関が .68〜.95 で、2組の差は打球間の幅より小さかった。打つ手の速さ・肩と腰のひねり・手首と球の距離は .16〜.45 で、打球どうしの違いとカメラの違いを区別できなかった。

採用した指標は `contact_form.v1` として、保存済みの打点と骨格から読み取り時に計算する。サーブは腰の速さの相関が最低で −.02 だったので、APIはサーブの腰の速さを理由付きで空にする。

フォア・ボレー・スマッシュでは、コートの対角で向かい合うカメラの組（視線の角度142〜168°）が最も悪く、ボレーの前後は .49、ネット向きの腰の速さは .44 まで下がった。残る2通りではボレーも .83〜.99 で一致した。比較で「違う」と言う差の目安は、3通りの最も悪い値から球種ごとに決めた。

[体幹と膝を選んだ先行の調査](000203-run-meiji-v6-shot-pose.md)では、ボールと腰の水平距離を「打点時刻の幅だけで大きく変わる」として保留した。今回は `s4_geometry.v6` が打点の時刻を1フレームより細かく当てはめたので、同じ量を前後と左右に分けて使えるようになった。標準pipelineの構成や現在の判断は変えない。

2組の一致は正しさの証明ではなく、4台に共通する偏りは見えない。結果は1試合・4人のもの。指標ごとの表、比較で使う差の目安、再現手順は[実行記録](../../runs/run-meiji-contact-form/README.md)に置いた。
