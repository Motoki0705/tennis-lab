---
id: run-i3927-match-learning-inputs
type: run
task: ball_refiner_3d
sequence: 38
recorded_at: '2026-12-08'
title: 試合内の学習入力と独立採点ラベルの照合
issue: 3927
provider: codex
date: '2026-12-08'
status: done
summary_impact: none
metrics:
  compared_training_clips: 3
  clips_with_player_feature_differences: 3
  converted_scoring_labels: 6
  moved_label_bytes: 43574
  match_prepared_clips: 69
  latest_scene_comparison_clips: 69
  post_merge_verified_preparation_arrays: 420
  event_pilot_candidates: 22
  sft_raw_video_hashes_equal: 4
  old_id_sft_evaluation_rows: 444
repro:
  command: bash knowledge/runs/run-i3927-match-learning-inputs/repro.sh
artifacts:
  run_dir: knowledge/runs/run-i3927-match-learning-inputs
parents:
  - group-i2600-motion-fusion
  - run-i2542-meiji-ball-events
---

旧シーンから抽出した選手特徴は #2600 の固定配列と一致した。採用中の試合シーンでは、同じ抽出器とSMPL-Xを使った比較3本の全てで選手特徴に差があった。既存の学習結果を比較する条件と、学習方式の採用判断は固定実験の証拠に基づく。 [比較の条件とSHA-256](../../runs/run-i3927-match-learning-inputs/README.md)

4視点映像を使った独立採点の6ラベルを試合内の評価用データへ追加した。イベント、採点対象フレーム、映像のSHA-256が一致した。固定SFT評価の444行は旧クリップIDを持ち、旧IDを除外集合から外した比較では、その444行がIDによる遮断から外れた。 [外部教師と評価データの照合](../../runs/run-i3927-match-learning-inputs/evidence/event-inputs.json)

最新公開版と試合内の準備結果を全69本で比較した。5配列のSHA-256、FPS、選手枠のID、イベント教師、採点対象範囲が全件一致した。 [全クリップのSHA-256](../../runs/run-i3927-match-learning-inputs/evidence/latest-scene-arrays.json)

実装を取り込んだmainで試合69本を再準備した。分割47/11/11、独立採点6本、420配列のSHA-256と準備目録が記録値と一致した。 [マージ後の再準備](../../runs/run-i3927-match-learning-inputs/evidence/post-merge-preparation.json)

短窓2本の候補・照合結果は固定短窓と一致した。試合内のRAW 4本からハッシュを再計算したSFT目録は既存の公開目録とバイト一致した。 [実データでの検証結果](../../runs/run-i3927-match-learning-inputs/evidence/consumer-migration.json)
