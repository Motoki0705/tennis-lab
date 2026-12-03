---
id: run-formal-review-severity-audit-20261203
type: run
task: review_evaluation
sequence: 16
recorded_at: '2026-12-03'
title: 正式レビューの深刻度とマージ停止の再判定
issue: 3259
provider: codex
date: '2026-12-03'
status: done
summary_impact: none
config:
  main_commit: 47593f914101d0d3266cf0983eb0c24bb27f79a8
  from_jst: '2026-11-15T00:00:00+09:00'
  captured_at_jst: '2026-12-03T12:38:56+09:00'
metrics:
  original_latest_reviews: 158
  original_latest_major_reviews: 140
  original_latest_findings: 481
  original_latest_distinct_prs: 162
  current_latest_reviews: 163
  archived_valid_reviews: 8
  previous_schema_valid_reviews: 41
  total_valid_reviews: 212
  total_findings: 562
  detailed_sample_reviews: 39
  detailed_sample_findings: 102
  current_policy_sample_stops: 32
  severity_policy_sample_stops: 25
  scope_policy_sample_missed_stops: 4
artifacts:
  run_dir: knowledge/runs/run-formal-review-severity-audit-20261203
parents: []
relations: []
papers: []
tags: []
---

当初報告の158回中140回のmajorと481件の指摘を元記録から再現した。対象PRは162件。規模別の最上位区分の分母は119回だった。取得時点までに進行に保存された有効結果は171回で、別に旧CLI形式の有効結果41回を確認した。

39回・102件の再判定では、現行なら32回が止まり、深刻度と停止理由を分ける案は25回を止める。差の7回は保存された証拠で再判定した結果であり、未発見の重大欠陥やマージ時間への効果は未測定。規模とパスでmajorを緩和する案は、止めるべき25回のうち4回を通す。

深刻度と根拠不足を分けて並行記録する段階までを推奨する。今回の監査はモデルの比較実行を対象に含まず、研究サマリーにある既存のモデル選定実験の判断を更新する根拠は追加していない。

[調査と導入案](../../runs/run-formal-review-severity-audit-20261203/README.md) · [集計表](../../runs/run-formal-review-severity-audit-20261203/tables.md) · [指摘の再判定](../../runs/run-formal-review-severity-audit-20261203/adjudications.csv) · [再現スクリプト](../../runs/run-formal-review-severity-audit-20261203/repro.sh)
