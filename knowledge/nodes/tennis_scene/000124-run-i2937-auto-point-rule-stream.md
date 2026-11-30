---
id: run-i2937-auto-point-rule-stream
type: run
task: tennis_scene
sequence: 124
recorded_at: '2026-11-30'
title: Meiji v5 69クリップでAutoの状態機械ポイントを保存・統計化し部品精度を評価
issue: 2937
provider: codex
date: '2026-11-30'
status: done
summary_impact: none
config:
  release: meiji_4cam/multiview-v5
  release_sha256: 50851e22503254c75f3cff9d60450c4c21f03f26c9bb51e9e82f2259d0c830e7
  reference_v4_sha256: 8e012944b1407d696a1ab1d325ae3c6b60cf26f071752510ea2fc688b031893c
  terminal_gt_sha256: 6e95776e4fb5aefbc3faa105898d2a65d32497842e59e87beb099c15d8abca02
  serve_observations_sha256: 95e39faefa2e6b18fde183207805982e4cede751216139303ddc4848dbb177b1
  estimator: point-outcome-v3/s4_geometry.v2
  inference_version: analytics.point_rule.v3
  statistics_version: analytics_statistics.v8
  clip_boundaries: [oracle_clip, observed]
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
  initial_observed_overpartitioned_clips: 9
  initial_observed_played_count: 78
  observed_played_count: 69
  observed_clips_differing_from_oracle: 0
  reference_terminal_inside_point: 49
  reference_terminal_frames: 56
  c3_auto_cells_reported: 110
  c2_auto_cells_reported: 8
  c3_oracle_and_observed_equal_cells: 1686
  auto_ingest_seconds_oracle: 16.46
  auto_ingest_seconds_observed: 13.51
  replay_wall_seconds: 75.615
repro:
  commit: 3fa63ad426503ae906bc024ef8ebdbd1dad44076
  command: OWNER="$owner" LINKS="$links" C2_AUTO_METRICS="$c2_metrics" OUT=outputs/2937-replay bash "$record_checkout/knowledge/runs/run-i2937-auto-point-rule-stream/repro.sh"
artifacts:
  run_dir: knowledge/runs/run-i2937-auto-point-rule-stream
  readme: knowledge/runs/run-i2937-auto-point-rule-stream/README.md
  metrics: knowledge/runs/run-i2937-auto-point-rule-stream/metrics.json
  evaluation_oracle: knowledge/runs/run-i2937-auto-point-rule-stream/evaluation-oracle.json
  evaluation_observed: knowledge/runs/run-i2937-auto-point-rule-stream/evaluation-observed.json
  evaluation_observed_initial: knowledge/runs/run-i2937-auto-point-rule-stream/evaluation-observed-initial.json
  evaluation_observed_v2: knowledge/runs/run-i2937-auto-point-rule-stream/evaluation-observed-v2.json
  cell_comparison: knowledge/runs/run-i2937-auto-point-rule-stream/comparison.json
parents:
- run-i2753-point-outcome-score-eval
- run-meiji-v5-identity-attribution-audit
- run-i2935-v5-analytics-modes
- run-i2934-meiji-v5-outcome-gt-line-calls
relations: []
papers: []
tags:
- meiji_4cam
- multiview_v5
- analytics
- point_outcome
---

## 考察 / Findings

#2753 の状態機械を C2 の Auto ingest に接続し、Meiji v5 の69クリップで保存済みの予測を読み戻した。oracle と observed はともに69点。勝者側は32件判定して誤り0、test は2/11、終了原因は30判定中29正解で macro F1 .589。開始サーブは66/69、試行は80/94が対応し、番号70/71、in/fault/let 53/57が正解。let は0/4だった。C1 の試行ごとの参照根拠を分けると、目視の選択例の in/fault/let 正解は5/8だった。

得点チームは29/69が正解。勝者側からA/Bへ写す際に3件を保留した。過去の仮置きのA側（−Y）を使うとサーブチームが63/63で逆になったため、試合設定を +Y とした。

最初の observed は78点だった。train/val で見つけた8本の同じエンド・サービスコートからの再試行を連結する規則を固定し、test の1本でも過分割が解消した。統合後は統計適格なショットを区切りに使い、評価対象の69行が oracle と一致した。参照終端を含んだ点は49/56で、開始サーブの検出と終端の誤差は残る。

C2 の1,548セルと照合して、参考推定は8から110に増えた。増えた102セルのうち、両チームのプレー点数は complete、残る100は partial。新設の点単位ラリー138セルは算出不可で、全体の扱いは両境界で一致した。固定 test における #2753 の勝者側判定2/11を再現したため、研究サマリーの「3Dイベントと採点」の判断を維持した。 [入力・split別の値・再現手順](../../runs/run-i2937-auto-point-rule-stream/README.md)
