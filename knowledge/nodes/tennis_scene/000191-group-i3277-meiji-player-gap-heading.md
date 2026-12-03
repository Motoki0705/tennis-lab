---
id: group-i3277-meiji-player-gap-heading
type: group
task: tennis_scene
sequence: 191
recorded_at: '2026-12-03'
title: 明治multiview-v6の人物の消失と向きの急変
issue: [3277, 3308]
date: '2026-12-03'
summary_impact: none
members:
- run-i3277-gvhmr-local-refit-g90f45
- run-i3277-single-view-exclusion-refit
- run-i3277-gvhmr-boundary-joint-fit
- run-i3277-reference-signed-heading-flip
- run-i3277-gvhmr-yaw-penalty
parents: []
relations:
- to: run-i2743-player-motion-d0
  rel: related
  note: D0 の評価manifestと採点定義を公開 v6 の CPU 再生に接続して固定した。
- to: run-meiji-player-motion-ablation
  rel: related
  note: v5 の heading 平滑化・後段 SMPL 補完の研究を引き継ぎ、v6 の保存観測から身体配置の上流処理を調べた。
papers: []
tags:
- meiji_4cam
- body_placement
- heading
---

## 研究の結論

明治 multiview-v6 の人物の短時間消失を減らすため、単独の外れ視点の除外、GVHMR の保存端点の保持、向きが大きく外れた区間の局所再配置を組み合わせた E014（G90F45）を採用した。消失区間は validation で46→13、事前登録した最終testで57→24。両 split で mesh 可用率が上がり、向きの主指標と全副指標は非劣性だった。局所再配置による向きの上積みは弱い参照と映像でのみ観測された。 [採用 run](000190-run-i3277-gvhmr-local-refit-g90f45.md) · [実装 PR #3404](https://github.com/Motoki0705/tennis-lab/pull/3404)

単一行の再配置（E003）では回収した行の向きが不安定になり、保存端点を既存区間と一緒に fit する方式（E004）と区間全体への補正 yaw 罰則（E013）では対象外の行が悪化した。参照の符号を使った反転（E012）の仮計算は、映像で参照の誤りと分かった行も改善に数えた。回収行の品質と対象範囲外への影響を、固定した主指標とは別に確かめた。 [E003](000186-run-i3277-single-view-exclusion-refit.md) · [E004](000187-run-i3277-gvhmr-boundary-joint-fit.md) · [E012](000188-run-i3277-reference-signed-heading-flip.md) · [E013](000189-run-i3277-gvhmr-yaw-penalty.md)

探索は予算の15件に達して終了した。次の研究で G90F45 を採点の基準にするには、公開 v6 を再生成するか、評価条件を再合意する必要がある。標準 GVHMR 経路への取り込みと評価結果は `summary.md` に反映済みで、この group は既存の判断と根拠をまとめる。 [最終報告](../../research/meiji-player-gap-heading/report.md) · [研究サマリー](../../summary.md#標準pipelinetennis_scene)
