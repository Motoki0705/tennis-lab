---
id: run-meiji-ball-selector-comparison
type: run
task: tennis_scene
sequence: 115
recorded_at: '2026-11-29'
title: Meiji-4camのボール2D観測選択7条件を固定testで比較
issue: 2833
provider: codex
date: '2026-11-29'
status: done
summary_impact: updated
config:
  dataset: meiji_4cam/video_000
  benchmark: multiview-v5
  splits: {train: 47, val: 11, test: 11}
  conditions: [R, C, W1, W8, G1, G8, G8-cont]
  detector_score_threshold: 0.5
  strict_match_fhd_px: 10
  sensitivity_source_and_fhd_px: [4, 20]
  loco_folds: 4
  loco_failure_fhd_px: 20
  event_rule_tolerance_frames: 2
  val_wasb_radius_diagonal: 0.036
  val_tracklet_fit_tolerance_diagonal: 0.006
  val_tracklet_link_tolerance_diagonal: 0.018
  val_recommendation: C
metrics:
  val_external_observed_frames: 22747
  test_external_observed_frames: 19404
  val_visual_audit_visible_frames: 177
  test_visual_audit_visible_frames: 166
  val_c_observed_2d_f1_10px: 0.593310
  val_g8_observed_2d_f1_10px: 0.584557
  test_c_observed_2d_f1_10px: 0.589708
  test_g8_observed_2d_f1_10px: 0.581209
  test_c_observed_loco_failure: 0.742527
  test_g8_observed_loco_failure: 0.762987
  test_c_observed_loco_coverage: 0.416048
  test_g8_observed_loco_coverage: 0.390435
  test_candidate_recall_at_1_thresholded: 0.417491
  test_candidate_recall_at_8_thresholded: 0.419398
  gpu_seconds_additional: 0
repro:
  commit: 223683e058e0ce275a5711032f23e8ca957b154d
  branch: codex/parent-2741-issue-2833-primary
  command: >-
    bash knowledge/runs/run-meiji-ball-selector-comparison/repro.sh test
    --evidence-root /mnt/wsl/tennis-data/home/kamimura/projects/tennis-lab/.worktree-outputs/parent-2741-issue-2741-data/tennis_scene/precompute/meiji-ball-evidence/i2741-v1
    --geometry-root /mnt/wsl/tennis-data/home/kamimura/projects/tennis-lab/.worktree-outputs/parent-2741-issue-2741-eval/loco-geometry/inventory-main
    --archived-clips /mnt/wsl/tennis-data/home/kamimura/projects/tennis-lab/.worktree-outputs/parent-2278-issue-2363-primary/i2363/i2363-all-v1/inputs/dataset/videos/video_000/clips
    --output outputs/meiji-ball-selector-comparison
artifacts:
  run_dir: knowledge/runs/run-meiji-ball-selector-comparison
  report: knowledge/runs/run-meiji-ball-selector-comparison/README.md
  selection: knowledge/runs/run-meiji-ball-selector-comparison/selection.json
  test_receipt: knowledge/runs/run-meiji-ball-selector-comparison/tables/test-receipt.json
  videos: knowledge/runs/run-meiji-ball-selector-comparison/tables/review-manifest.json
  output_dir: .worktree-outputs/parent-2741-issue-2833-primary/meiji-ball-selector-comparison
parents:
- run-i2741-meiji-ball-evidence
- run-i2363-trt-player-video
relations: []
papers: []
tags:
- meiji_4cam
- ball_detection
- loco
---

## 考察

Meiji-4camの11 val・11 testに固定検出器と球に依存しない共通幾何を使い、raw、現行、WASB着想ゲート、tracklet DPを比較した。W/GのKペアはvalで共通設定を選び、方向転換を無効化したG8-contも含めて固定testを一括採点した。valで現行Cを維持する判定を固定testも支持した。外部参照でC→G8の10 px F1は−0.85ポイント（clip単位95%区間 −1.34〜−0.42）、LOCO failureは＋2.05（＋1.44〜＋2.88）。AI目視の同じ差はF1 ＋0.22、failure ＋1.81ポイントで、両区間が0を含んだ。 [7条件・感度・対比較](../../runs/run-meiji-ball-selector-comparison/README.md)

固定testでKを1から8に増やしたときの候補上限の差は、閾値前の約14ポイントから、全方式に共通のscore閾値0.5の適用後は0.19ポイントに縮み、候補再選択で回復できる余地はほぼ消えた。今後は今回の共通閾値での結果を基準に、検出器側の改善やscoreを考慮した候補比較を通じて、閾値の扱いを別実験で検討する。 [固定testの候補上限](../../runs/run-meiji-ball-selector-comparison/tables/test-oracle.csv)

方向転換の有無によるLOCO failure差は0.08ポイントで、少数の投影を救った。G8は20 px超の観測を減らした一方で、観測欠測と接触窓のLOCO failureを増やした。Cの平滑化はtestで988点を10 px未満に移し、156点を一致幅の外へ移した。 [採否とLOESSの内訳](../../runs/run-meiji-ball-selector-comparison/tables/test-cost-and-traces.json)

Mは外部参照とheld-out投影が支持した低順位の候補45点に対し、固定のAI目視で低順位だけが一致した事例は0点だったため見送る。Ilinは両端を観測で挟んだ0.20秒以内の欠測に限って比較する根拠がある。Cが欠測とした短区間のうち、valのraw誤位置は外部参照で367点、事前固定のAI目視で5点確認した。Ilearnは独立なtrain参照の不足で保留。 [条件付き追加の根拠](../../runs/run-meiji-ball-selector-comparison/tables/val-conditional-additions.json)
