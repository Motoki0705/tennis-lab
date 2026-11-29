---
id: run-i2749-multiview-tracking-ablation
type: run
task: tennis_scene
sequence: 111
recorded_at: '2026-11-29'
title: Meiji 4camのクリップ内ID追跡と観測再割当
issue: 2749
provider: codex
date: '2026-11-29'
status: done
summary_impact: updated
config:
  dataset: meiji_4cam
  video: video_000
  benchmark_version: multiview-v5
  manifest_sha256: 50851e22503254c75f3cff9d60450c4c21f03f26c9bb51e9e82f2259d0c830e7
  checksums_sha256: d9a1d0ce37955b811ee4550d9f4839bd0007ae891faba60a6653df98a8fa6e0b
  dev_clips: [clip_007, clip_013, clip_018, clip_029]
  test_clips: [clip_044, clip_049, clip_056, clip_061]
  diagnosis_clips: [clip_014]
  adopted: T2
  slot_solver_limit_seconds: 5
metrics:
  clips: 69
  input_frames: 46228
  baseline_four_measured: 43726
  baseline_four_with_interpolation: 43966
  baseline_missing_frames: 2502
  independent_cause_no_valid_candidate: 211
  independent_cause_duplicate_skeleton: 0
  independent_cause_intra_track_id_mix: 59
  independent_cause_selection_excluded: 88
  independent_cause_temporal_disconnect: 2031
  independent_cause_unresolved: 113
  test_frames: 2986
  test_t0_four_correct: 2187
  test_t2_four_correct: 2676
  test_t0_idf1: 0.9542960041
  test_t2_idf1: 0.9755646990
  test_t0_hota: 0.9214644551
  test_t2_hota: 0.9544539431
  test_leave_one_out_correct_four_delta: -489
  test_new_mixed_candidates: 2
  t0_four_mesh_by_clip: [195, 253, 726]
  t2_four_mesh_by_clip: [453, 460, 988]
repro:
  commit: a436c22eaec2740d19d409da2af7826baff800bf
  branch: codex/parent-2749-issue-2749-primary
  command: bash knowledge/runs/run-i2749-multiview-tracking-ablation/repro.sh
  frozen_sha256: ec4ea459c8125c9626de968f901d988262732251372fe1fce69ad3c6833ab638
  test_receipt_sha256: adb3a56deda7208b4d9f7c50896e2df23f5da527e65a5ea8cde7aa198905a702
artifacts:
  run_dir: knowledge/runs/run-i2749-multiview-tracking-ablation
  report: knowledge/runs/run-i2749-multiview-tracking-ablation/README.md
  metrics: knowledge/runs/run-i2749-multiview-tracking-ablation/factorial.json
  annotations: knowledge/runs/run-i2749-multiview-tracking-ablation/annotation_summary.json
  causes: knowledge/runs/run-i2749-multiview-tracking-ablation/missing_causes.json
  body: knowledge/runs/run-i2749-multiview-tracking-ablation/body_comparison.json
  diagnostic_figure: knowledge/runs/run-i2749-multiview-tracking-ablation/clip_014_f255.png
  comparison_metadata: knowledge/runs/run-i2749-multiview-tracking-ablation/comparison_videos.json
  reassignment_review: knowledge/runs/run-i2749-multiview-tracking-ablation/reassignment_review.json
parents:
- run-i2445-multiview-tracking
relations: []
papers: []
tags:
- meiji_4cam
- multiview_tracking
- ablation
---

## 考察

短窓の幾何追跡と選手の核を共通にし、元の実測3D候補を選び直すT2を既定にした。検証したCLIP-ReIDの費用は採用候補を変えなかった。全入力候補と実測・補間の区別を維持し、分割された区間と元trackletの対応をバージョン付きの来歴へ保存する。 [実装の公開契約](../../../src/tennis_scene/multiview_tracking/README.md)

| 同一撮影の分割 | T0 | T1 | T2 | T3 |
| --- | ---: | ---: | ---: | ---: |
| dev 正しい4人 /2,246 | 1,457 | 1,457 | 1,919 | 1,919 |
| 凍結test 正しい4人 /2,986 | 2,187 | 2,187 | 2,676 | 2,676 |
| 凍結test IDF1 | 0.95430 | 0.95430 | 0.97556 | 0.97556 |

testは元映像と4台の元検出行で独立に注釈し、元ソースのdev/testフレーム重複は0。一度のtestで採用からOを外すと489時刻の改善が消えた。新たに採用した2候補は別人が支持しており、正解に数えていない。devで確認した残差と追加S・C・Pを見送った理由は、原論文に基づく方式の適用範囲とともに実行記録に保存した。 [2×2とleave-one-out](../../runs/run-i2749-multiview-tracking-ablation/README.md#22比較)

69本で再現した4枠実測未達2,502時刻のうち、時間分断2,031、有効候補不足211、選別除外88、同一トラック内の人物混入59、同じ人物の2枠同時採用0、判定不能113。注釈は元2D観測の目視サンプルと時系列対応に基づく。 [各時刻の証拠](../../runs/run-i2749-multiview-tracking-ablation/missing_causes.json)

`clip_013`、`clip_014`、`clip_029` の4人配置済みメッシュは195→453、253→460、726→988時刻。HMR2、GVHMR、配置、組立を各条件で新しいストアに再計算し、元のボール配列は一致した。 [Scene・追跡digest、棄却と計時](../../runs/run-i2749-multiview-tracking-ablation/body_comparison.json)

レビュー後に固定v5の69本を再生した。有効な支持視点が矛盾する7候補対は重複から未確定に変わった。全69本の追跡配列と診断・dev・testの採点は一致した。 [修正後の比較](../../runs/run-i2749-multiview-tracking-ablation/reassignment_review.json)

#2742との2×2ではここで決めた局所IDを入力として固定する。#2746の旧入力の識別子を引き継ぐ場合は、clipのsource、tracking artifact、選別済み局所IDをキーとし、変更した枠は元観測を使って再連結する。外観アダプタのキーは元のclip、camera、frame、検出行と成果物identity。 [#2742](https://github.com/Motoki0705/tennis-lab/issues/2742) · [#2746の関連記録](000109-run-i2746-cross-clip-player-id-ablation.md)
