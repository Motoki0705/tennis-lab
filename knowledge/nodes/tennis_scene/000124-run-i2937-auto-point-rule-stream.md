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
  statistics_version: analytics_statistics.v9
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
  c2_auto_reference_cells: 8
  c3_auto_reference_cells: 56
  c3_auto_bounds_cells: 54
  c3_auto_unavailable_cells: 1576
  c3_oracle_and_observed_equal_cells: 1686
  auto_ingest_seconds_oracle: 24.76
  auto_ingest_seconds_observed: 34.13
  replay_wall_seconds: 155.279
repro:
  commit: 1a90df60f59e591e7d6ed1c67bdb46f4f45afcc9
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
  confirmation_audit: knowledge/runs/run-i2937-auto-point-rule-stream/confirmation-audit.json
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

C2 の1,548セルから、参考推定は8→56、上下限は0→54、算出不可は1,540→1,576、確定値は0のまま。新設の点単位ラリー138セルはすべて算出不可。初回レビューの C3 で参考推定だった110セルのうち、54セルを今回の修正で上下限へ移した。すべて分母0で区間 [0, 1] となった。両境界の1,686セルの値・状態・端点は一致した。固定 test の勝者側判定2/11を再現し、研究サマリーの「3Dイベントと採点」の判断を維持した。 [入力・split別の値・再現手順](../../runs/run-i2937-auto-point-rule-stream/README.md)

## 率の分母の監査

69本の oracle における判定数 / 参照数。参照は C1 の試行根拠と終了原因 GT、および確認済みスコアの得点側。誤判定も判定数に含め、参照不明は別に数えた。

| 経路・対象 | 参照結果別の判定数 / 参照数 |
|---|---|
| `point_rule_serve_outcome` のサーブ結果 | in 49/69（71.0%）、fault 5/6（83.3%）、let 3/4（75.0%）、不明 10/15（66.7%） |
| `point_rule_winner` の勝者側 | ネットミス14/20（70.0%）、無返球5/16（31.3%）、長い out 7/14（50.0%）、横の out 2/8（25.0%）、その他3/4（75.0%）、不明1/7（14.3%） |
| 同経路の A/B | サーブ側勝ち16/32（50.0%）、レシーブ側勝ち13/37（35.1%） |
| `point_rule_terminal_cause` の終了原因 | ネットミス14/20（70.0%）、無返球5/16（31.3%）、長い out 6/14（42.9%）、横の out 2/8（25.0%）、その他3/4（75.0%）、不明1/7（14.3%） |
| 同経路のエース判定 | エース0/1、非エース30/61（49.2%）、不明1/7（14.3%） |
| 同経路のダブルフォルト判定 | 非ダブルフォルト30/62（48.4%）、不明1/7（14.3%） |
| `point_rule_serve_outcome` によるダブルフォルトの否定 | 非ダブルフォルト21/62（33.9%）、不明3/7（42.9%） |

参照にはダブルフォルトが0件で、その判定率は観測できなかった。参照エース1件は勝者と終了原因が保留だった。通常の in は着地、無返球は連続した2バウンド、ネット停止はネット近傍の停止、ダブルフォルトは第2サーブへの遷移が必要になる。率ではこれらの判定を結果依存とし、条件別の勝率にも勝者の経路を適用した。件数は範囲と保留数を付けて残した。この監査では閾値を動かしていない。 [判定率の機械可読データ](../../runs/run-i2937-auto-point-rule-stream/confirmation-audit.json)
