---
id: run-i2937-b2-ball-first-pilot
type: run
task: tennis_scene
sequence: 125
recorded_at: '2026-11-30'
title: 未分割のMeiji video_000でB2ボール先行1段目を5分試験実行し、全長投入の可否を判定
issue: 2937
provider: claude
date: '2026-11-30'
status: done
summary_impact: none
config:
  video: meiji_4cam/video_000
  integrated_analytics_commit: 1a90df60f59e591e7d6ed1c67bdb46f4f45afcc9
  range_sec: [150.0, 450.0]
  chunk_seconds: 60
  export_fps: 59.94
  export_crf: 17
  ball_checkpoint_sha256: 37f4c59aead00062829280ad591b3874886978891104a290f704a2c33c3c1b36
  ball_points_method: current
  camera_alignment_sha256: 3b10d430436f7730dcac678a4741a5d1b9905ad6f9f56052f60bb16427b547c2
  window_selection: train+val coverage >= 0.95, smallest pilot window fraction
  window_merge_gap_s: 8.0
  window_lead_s: 1.5
  window_tail_s: 3.0
  gate: GPU <= 1.3 x (17 h ball+people, 1.5 h body) and pilot oracle coverage >= 0.95
metrics:
  pilot_synchronized_frames: 17980
  pilot_oracle_clips: 12
  export_wall_s: 1686
  ball_gpu_wall_s: 1218
  ball_s_per_camera_frame: 0.01693
  dataset_bytes: 1220849299
  ball_store_bytes: 2840757491
  window_export_wall_s: 3403
  windows_dataset_bytes: 972044958
  valid_3d_fraction_pilot: 0.278
  valid_3d_fraction_oracle_clips: 0.412
  pre_pilot_window_fraction: 0.564
  pre_pilot_pilot_coverage: 0.75
  selected_train_val_coverage: 0.9655
  selected_test_coverage: 1.0
  selected_pilot_coverage: 1.0
  selected_window_fraction: 0.796
  selected_ball_and_people_h_linear_low: 19.29745
  selected_ball_and_people_h_linear_high: 20.00522
  selected_body_h_linear_low: 2.01926
  selected_body_h_linear_high: 2.53460
  selected_total_gpu_h_linear_low: 21.31671
  selected_total_gpu_h_linear_high: 22.53982
  selected_total_gpu_h_conservative_low: 21.75951
  selected_total_gpu_h_conservative_high: 23.01095
  full_stage1_storage_gb: 32.6
  launched: false
repro:
  commit: 6b9595c88b19245fd4a2bf14864107803be3d567
  command: bash knowledge/runs/run-i2937-b2-ball-first-pilot/run_stage1.sh <out> 150 450 <ckpt root> <camera_alignment.json>
artifacts:
  run_dir: knowledge/runs/run-i2937-b2-ball-first-pilot
  readme: knowledge/runs/run-i2937-b2-ball-first-pilot/README.md
  windows: knowledge/runs/run-i2937-b2-ball-first-pilot/windows.json
  tuning: knowledge/runs/run-i2937-b2-ball-first-pilot/tune.json
  extrapolation: knowledge/runs/run-i2937-b2-ball-first-pilot/extrapolation.json
  window_export: knowledge/runs/run-i2937-b2-ball-first-pilot/window-export.json
parents:
- run-i2937-auto-point-rule-stream
- run-i2741-meiji-ball-evidence
relations: []
papers: []
tags:
- meiji_4cam
- analytics
- point_outcome
- ball_reconstruction
---

## 考察 / Findings

段階Bで推奨したB2（ボール先行の2段）の1段目を、未分割の `video_000` の150〜450 sで実行した。区間には、oracleクリップが12本含まれる。1段目は、60 sチャンクの書き出し、i935のボール2D、固定カメラでの3D、窓の切り出しの4工程からなる。ボール工程はGPU halfで1,218 s（0.0169 s/カメラframe）だった。3Dが有効なframeは27.8%だった。書き出しはCPUで、チャンクが1,686 s、窓が3,403 sだった。窓の書き出しで、登録のlockが入れ子になってworkerが止まる不具合が見つかった。全長でも起きていたもので、`6b9595c88` で直した。

試験実行の前に決めた窓（3 s以内の飛行を結合）では、窓の割合は0.564だった。被覆は9/12にとどまった。覆えなかった3本は、どれも点の中で飛行が3.1〜7.3 s途切れていた。窓の定数は、69本のoracleクリップで選び直した。ボールはnode 112の検出から作り直し、train+valだけで選んだ。結合8 s・前置き1.5 s・後置き3 sで、被覆はtrain+val 56/58、test 11/11、試験区間12/12になった。ただし、窓の割合は0.796になった。

全長の線形外挿はGPU 21.32〜22.54 h。旧経路のCLI全体を人物単価に使うと身体復元が重複するため、DINO・ViTPoseと外観のモデル区間、3D候補・選手枠のCPU計時、新経路の身体復元を個別に使った。ボールと人物は19.30〜20.01 h、身体は2.02〜2.53 h。最小の適格窓でも身体の上限1.95 hを超え、全長投入を見送った。窓release・共有コート再束縛・auto_linkと公開の追加費用は未計測。

観測として、点と点の間にも1〜7本の飛行があった。点の間で最も長い途切れは、5本が6.8 s以下だった。一方、点の中の途切れは最大7.3 sあった。結合間隔では、2つを分けられない。検出器のボールの欠落で点の中が途切れ、返球などで点の間に飛行がある、という仮説を立てた。B2を続けるなら、次の2点が要る。

- 点の中の欠落を減らすこと。外部ボールは有効率99.4%で、その効果を調べる。
- 点の間を除く手掛かり。サーブの位置や姿勢を使う。

あるいは、窓を使わず全長を処理する案（B1）と比べ直す。

summaryには、未分割動画をどう処理するかの判断がまだない。この結果は採否を決めるものではないので、summaryは更新しない。全長の扱いは、親issue #2748で判断する。[計測・調整の全表・外挿・未確認事項](../../runs/run-i2937-b2-ball-first-pilot/README.md)

外挿の保存容量は1段目で計約32.6 GB（チャンク7.9、ボール18.4、窓6.3 GB）。数字は前任の試験実行の保存物と照合した。統合後の実装差分は analytics にあり、試験の書き出し・ボール工程・窓の算出は前任の版を実測の根拠として残す。窓の改善・2段目・全長評価は #2961 へ引き継いだ。研究サマリーの「3Dイベントと採点」の採用判断はこの試験の対象外で、評価済みの範囲は B2 の1段目と外挿。 [条件・実測・外挿](../../runs/run-i2937-b2-ball-first-pilot/README.md)
