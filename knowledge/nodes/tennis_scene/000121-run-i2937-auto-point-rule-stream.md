---
id: run-i2937-auto-point-rule-stream
type: run
task: tennis_scene
sequence: 121
recorded_at: '2026-11-30'
title: Meiji v5 69クリップでAutoの状態機械ポイントを保存・統計化し部品精度を評価
issue: 2937
provider: claude
date: '2026-11-30'
status: done
summary_impact: none
config:
  release: meiji_4cam/multiview-v5
  release_sha256: 50851e22503254c75f3cff9d60450c4c21f03f26c9bb51e9e82f2259d0c830e7
  reference_v4_sha256: 8e012944b1407d696a1ab1d325ae3c6b60cf26f071752510ea2fc688b031893c
  terminal_gt_sha256: 6e95776e4fb5aefbc3faa105898d2a65d32497842e59e87beb099c15d8abca02
  estimator: point-outcome-v3/s4_geometry.v2
  inference_version: analytics.point_rule.v1
  clip_boundaries: oracle_clip (complete), observed (design check)
  team_a_court_side: 1
  serve_match_window_s: 0.425
  point_opening_gap_s: 4.0
metrics:
  clips: 69
  winner_side_decided: 32
  winner_side_wrong: 0
  test_winner_side_decided: 2
  cause_decided: 30
  cause_wrong: 1
  cause_macro_f1: 0.5889483065953653
  test_cause_macro_f1: 0.125
  opening_serve_detected: 66
  serve_attempt_reference: 94
  serve_attempt_matched: 80
  serve_attempt_precision: 1.0
  serve_number_decided: 71
  serve_number_correct: 70
  serve_result_decided: 57
  serve_result_correct: 53
  let_detected: 0
  let_reference: 4
  server_team_correct: 63
  winner_team_correct: 29
  observed_overpartitioned_clips: 9
  observed_played_count: 78
  observed_v2_played_count: 69
  observed_v2_clips_differing_from_oracle: 0
  c3_auto_cells_reported: 110
  c2_auto_cells_reported: 8
  auto_ingest_seconds_oracle: 18
repro:
  commit: 5b9be1a74
  command: OWNER=<team> LINKS=<auto_link dir> OUT=outputs/i2937 bash knowledge/runs/run-i2937-auto-point-rule-stream/repro.sh
artifacts:
  run_dir: knowledge/runs/run-i2937-auto-point-rule-stream
  readme: knowledge/runs/run-i2937-auto-point-rule-stream/README.md
  metrics: knowledge/runs/run-i2937-auto-point-rule-stream/metrics.json
  evaluation_oracle: knowledge/runs/run-i2937-auto-point-rule-stream/evaluation-oracle.json
  evaluation_observed: knowledge/runs/run-i2937-auto-point-rule-stream/evaluation-observed.json
  evaluation_observed_v2: knowledge/runs/run-i2937-auto-point-rule-stream/evaluation-observed-v2.json
  cell_comparison: knowledge/runs/run-i2937-auto-point-rule-stream/comparison.json
parents:
- run-i2753-point-outcome-score-eval
- run-meiji-v5-identity-attribution-audit
relations: []
papers: []
tags:
- meiji_4cam
- multiview_v5
- analytics
- point_outcome
---

## 考察 / Findings

#2753の状態機械をAuto ingestのrule streamに接続し、Meiji v5の69クリップでポイント行を保存して統計まで通した。評価は、保存済みの予測をGT-freeのexportから読み戻して行い、同じ状態機械の判定を再実行していない。oracleクリップ境界での勝者・原因・時刻・(B)採点連鎖の値は、#2753 v3の `auto_events` と全体・testとも一致した（勝者の判定32/69・誤り0、testは2/11、原因macro F1 .589・誤確定1/30）。保存によって判定は変わっていない。

部品の誤差を分けて見ると、次のとおり。

- 開始サーブは66/69検出し、サーブ試行のprecisionは1.0、recallは.851だった。サーブ番号は71判定で70正解。
- letは4件とも検出できず、inは21件が保留または未検出だった。
- 勝者の保留は、接触側が不明（14件）と、バウンド前の捕球（7件）が主因だった。
- 側をA/Bへ写像する段階で、組の不在によりさらに3件を失い、得点チームの正解は29件になった。

勝者を判定できた29点だけで計算した率は、GTの69点の率から最大0.12離れた。判定できる点に偏りがあるという仮説は、C5で検証する。

観測として、C2の仮置き設定 `team_a_court_side: -1` では、サーブ側チームが63/63で `pair_mapping_wrong` になった。試合の事実（先サーブのAが+1側）を与えると63が正解になり、点・試行・原因・セル状態は2つの設定で一致した。

未分割動画向けの `observed` 境界では、9本が2点に分かれ、`point.played_count` は78（実際は69）になった。2つ目の区間はラリーの途中から始まる。区切りの規則上、4.0 s以上ショットが検出されなかったことになる。ショットの検出漏れとサーブ候補判定の重なりが原因という仮説を立てた。段階Bでtrain/valの8本を調べると、2つ目の区間はどれも、faultかletの後に同じエンド・同じサービスコートから打たれたサーブで始まっており、この仮説は当たらなかった。勝者が未決の点をそのまま続ける規則（`7eb80aced`、`analytics.point_rule.v2`）にすると、69本すべてが1点になり、`point.played_count` は69/69、点の行はoracleと全項目で一致した。

全長動画の段階Bでは、標準pipelineの長さの上限（約68 s）のため、全長を1シーンにする案は成り立たない。ボール先行で窓を切る2段の案（GPU約14〜17 h）を推奨し、固定チャンク案（約33 h）と人物先行案（約21 h）と比較した。

統計のセルは、C2 Autoの報告8件からC3では110件になった。得点が要る指標は `score_reconstruction_unavailable` のままで、C4に残す。summaryの「3Dイベントと採点」の判断（規則v3のtest勝者判定がoracle 6/11、自動2/11）は、本番Autoの保存経路でも同じ値で再現した。そのためsummaryは変えない。observedの過分割と段階Bの採否は、C2〜C5の統合時に親issue #2748で判断する。 [条件・split別の表・伝播・段階Bの見積もり](../../runs/run-i2937-auto-point-rule-stream/README.md)
