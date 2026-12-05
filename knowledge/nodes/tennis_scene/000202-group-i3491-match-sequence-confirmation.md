---
id: group-i3491-match-sequence-confirmation
type: group
task: tennis_scene
sequence: 202
recorded_at: '2026-12-05'
title: 明治 V6 の全試合 DP の採用と限界
issue: 3491
summary_impact: updated
members:
- run-i3495-confirmation-bounded-single-point
- run-i3495-confirmation-robust-radius
- run-i3495-confirmation-independent-observations
parents: []
papers: []
tags: []
---

## 研究の結論

研究 #3491 は14件の実験を行い、事前登録した E012 の最終 test を1回採点して、停止条件「成功」を満たした。最小棄却の経路で得られる一意性を DP と別に計算した E001 では、train の無介入で得点後スコアが両モードとも上限まで2点、勝者 A/B と終了原因は上限に達していた。観測が劣化したときに確定を保つことを優先した。 [一意性の上限と保留の分類](../../research/match-sequence-confirmation/experiments/E001.md#観測)

- E012 の `bounded_single_point` を採用した。終端条件ありの最終 test で得点後スコアの確定が6 → 7/11、欠測・時刻ずれの4水準で全 seed の勝者保持が改善した。誤確定は各モードで4 → 0件。 [E012 の採用根拠](000201-run-i3495-confirmation-bounded-single-point.md)
- E010 は、追加の棄却1グループで確定が変わるときに保留する規則を棄却した。両モードの無介入で A/B の勝者の確定が34 → 8点になり、非劣性を満たさなかった。 [E010 の棄却根拠](000199-run-i3495-confirmation-robust-radius.md)
- E013 は、独立した観測の食い違いを使う規則を C20 の誤観測に対して棄却した。誤った観測はその事実を支える唯一の源で、照合相手がなかった。 [E013 の棄却根拠](000200-run-i3495-confirmation-independent-observations.md)

全試合 DP を導入した C18 の根拠は、69点の正しい得点遷移を一つの経路に残せたことだった。今回の test でも、E012 は欠測と時刻ずれを含む各モード14条件すべてで正解経路を保った。単一の観測源が強く誤る場合の頑健さは、独立した裏づけを増やせるかに依存する。 [C18 の方式比較](000183-run-i3353-match-sequence.md) · [C19 の入力と制約](000192-run-i3390-match-sequence-ablation.md)

## 統計への接続

C21 の再生成で得点後スコアと A/B の勝者の確定数は増えた。規則から導いた「結果に依存する根拠」は率の独立な分母から外すため、主要な率は A・B とも区間 [0, 1] だった。経路と矛盾しない区間と未確定点数を選手に示す方針を #3545 で検討する。 [取り込み PR #3527](https://github.com/Motoki0705/tennis-lab/pull/3527) · [統計方針の見直し #3545](https://github.com/Motoki0705/tennis-lab/issues/3545) · [研究の最終報告](../../research/match-sequence-confirmation/report.md)
