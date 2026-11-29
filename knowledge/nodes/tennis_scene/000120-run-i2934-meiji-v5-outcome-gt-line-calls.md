---
id: run-i2934-meiji-v5-outcome-gt-line-calls
type: run
task: tennis_scene
sequence: 120
recorded_at: '2026-11-30'
title: 明治V5の終了原因GT接続と幾何ライン判定の評価
issue: 2934
provider: claude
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
  gt_out_long: 14
  gt_out_wide: 8
  gt_unknown: 7
  cells_per_policy: 1646
  cells_changed_default: 487
  cells_changed_low: 495
  cells_changed_no_drafts: 63
  cells_worsened_any_policy: 0
  rally_points_none: 12
  rally_points_default: 32
  line_call_gt_terminal_out_references_high: 19
  line_call_gt_terminal_out_decisive_high: 15
  line_call_gt_terminal_out_f1_high: 1.0
  line_call_gt_terminal_out_f1_low: 0.970
  line_call_returned_in_coverage: 0.701
  line_call_decisive_below_0_15m: 0
  near_line_observed_landings_within_0_5m: 27
repro:
  commit: 8a9a09037
  command: knowledge/runs/run-i2934-meiji-v5-outcome-gt-line-calls/run.sh
artifacts:
  run_dir: knowledge/runs/run-i2934-meiji-v5-outcome-gt-line-calls
  summary: knowledge/runs/run-i2934-meiji-v5-outcome-gt-line-calls/summary.json
  line_calls: knowledge/runs/run-i2934-meiji-v5-outcome-gt-line-calls/line-calls.json
parents:
- run-i2753-terminal-cause-gt
- run-meiji-v5-identity-attribution-audit
relations:
- to: run-i2753-point-outcome-score-eval
  rel: related
  note: 同じ終了原因GTを、点の推定ではなく幾何ライン判定の参照に使った。clip_008・028の線際着地は両方で保留側に入った。
papers: []
tags: [meiji_4cam, multiview_v5, analytics, point_outcome_gt]
---

終了原因GT v1の69点をV5のingestに保存し、統計を方針別に生成した。既定（全出典・high）では1,646セル中487セルが改善し、悪化したセルは0件だった。採用されたGT単位はほぼAI下書きで、各セルの経路に列挙した。幾何ライン判定は、high方針のGT終端アウト15件・イン13件をすべて正しく判定した（F1 1.0）。一方、線から0.15 m未満では一度も判定せず、線際の精度は評価できていない。low方針では、clip_041 のGT out_wide（AI下書き、low）を+1.57 mでインと判定した1件が食い違った。returned-in はイン側で線から遠い着地に偏る参照である。全打球の着地GTは不要で、線際の150件（線際100、対照50）に絞った独立GTを提案する。

監査の途中で、GT終端の証拠範囲の誤りと、S3の文脈保留を解いた接触の出典記録の欠落を見つけて直した。数値は修正後の再実行による。summary.md の現在の判断（自動確定には独立ラベルが必要）は変わらない。GTは評価専用で、標準pipelineの構成も変えていない。線際GTは提案の段階で、親issue #2748 での合意後に次の実験として要約へ載せる。 [方針別の変化・ライン判定の表・線際GTの提案・再現手順](../../runs/run-i2934-meiji-v5-outcome-gt-line-calls/README.md)
