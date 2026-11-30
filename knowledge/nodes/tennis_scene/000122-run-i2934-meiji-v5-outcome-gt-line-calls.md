---
id: run-i2934-meiji-v5-outcome-gt-line-calls
type: run
task: tennis_scene
sequence: 122
recorded_at: '2026-11-30'
title: 明治V5の終了原因GT接続と幾何ライン判定の評価
issue: 2934
provider: codex
date: '2026-11-30'
status: done
summary_impact: none
config:
  benchmark: meiji_4cam/multiview-v5
  terminal_gt: tennis_point_outcome_gt.v1
  policies:
    default: {sources: [ai_draft, human_reviewed, human_corrected], min_confidence: high}
    low: {sources: [ai_draft, human_reviewed, human_corrected], min_confidence: low}
    no_drafts: {sources: [human_reviewed, human_corrected], min_confidence: low}
  postgres: '17.12'
  alembic_head: '0004'
metrics:
  gt_points: 69
  gt_ai_draft: 68
  gt_human_corrected: 1
  gt_high_confidence: 58
  gt_low_confidence: 11
  gt_out_long: 14
  gt_out_wide: 8
  gt_unknown: 7
  cells_per_policy: 1646
  cells_changed_default: 287
  cells_changed_low: 295
  cells_changed_no_drafts: 17
  cells_worsened_any_policy: 0
  rally_points_none: 12
  rally_points_default: 32
  line_call_gt_terminal_out_references_high: 19
  line_call_gt_terminal_out_decisive_high: 15
  line_call_gt_terminal_out_f1_high: 1.0
  line_call_gt_terminal_out_f1_low: 0.970
  line_call_returned_in_coverage: 0.953
  line_call_returned_in_references: 149
  line_call_return_before_bounce: 49
  line_call_return_order_unknown: 37
  line_call_decisive_below_0_15m: 0
  near_line_observed_landings_within_0_5m: 27
repro:
  commit: f1f8767154dab8c5f762f73d6412aad3790a11e3
  command: knowledge/runs/run-i2934-meiji-v5-outcome-gt-line-calls/run.sh
artifacts:
  run_dir: knowledge/runs/run-i2934-meiji-v5-outcome-gt-line-calls
  summary: knowledge/runs/run-i2934-meiji-v5-outcome-gt-line-calls/summary.json
  line_calls: knowledge/runs/run-i2934-meiji-v5-outcome-gt-line-calls/line-calls.json
parents:
- run-i2753-terminal-cause-gt
- run-meiji-v5-identity-attribution-audit
- run-i2914-meiji-statistics-shared-inputs
relations:
- to: run-i2753-point-outcome-score-eval
  rel: related
  note: 同じ終了原因GTを、点の推定ではなく幾何ライン判定の参照に使った。clip_008・028の線際着地は両方で保留側に入った。
papers: []
tags: [meiji_4cam, multiview_v5, analytics, point_outcome_gt]
---

明治V5の69クリップで終了原因GTを保存し、サーブ94試行の判定根拠を照合した。highのイン58件はV4の着地後返球57件と目視エース1件。フォルト4件は選別された目視ネットフォルトだった。結果依存の試行を確定率から外すと、Aの第1サーブ成功率は19/19から、深さ4 m以上の確定着地アウト率は0/23から算出不可になった。既定方針では1,646セルのうち287セルがGT未指定の結果から変化した。GTが役割を確定した返球4件は、Aの打球数から下書き出典を追える。

ライン評価では、V4で着地後の返球149件を参照とし、着地前49件と順序不明37件を別に報告した。着地後の幾何判定は142/149件。highの終端判定ではアウト15件・イン13件が一致したが、線から0.15 m未満の判定は0件だった。returned-inには線から遠いインへの偏りがある。全打球へのGT付与は見送り、線際100件と対照50件の独立GTを提案する。 [監査・再現](../../runs/run-i2934-meiji-v5-outcome-gt-line-calls/README.md)

`summary_impact: none` は、詳細な判定を自動確定するには独立ラベルが必要だという既存の判断を支持するため。線際GTの作成は提案段階にある。
