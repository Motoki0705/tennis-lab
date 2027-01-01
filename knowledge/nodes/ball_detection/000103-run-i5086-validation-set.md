---
id: run-i5086-validation-set
type: run
task: ball_detection
sequence: 103
recorded_at: '2027-01-01'
title: 代表的な32クリップの検証セットで、ボール検出・選手検出・追跡・選手抽出を測り直す（付録A.1）
issue: 5086
provider: claude
date: '2027-01-01'
status: done
summary_impact: updated
config:
  validation_set: meiji-2d-val-v1
  clips: 32
  videos: 112
  frames: 119302
  source: 1920x1080, 59.94 fps
  ball_input: 1280x720 -> 512x288
  ball_tolerance_px_1080p: 6
  people_threshold: 0.30
  people_truth: projected 3D bodies
  precision: tensorrt fp16
metrics:
  visible_balls: 94568
  player_boxes: 376789
  tracknetv2_every1_6px: {recall: 0.3265, near: 0.507, far: 0.143, precision: 0.759, f1: 0.4566}
  wasb_every1_6px: {recall: 0.4384, near: 0.6128, far: 0.262, precision: 0.7402, f1: 0.5506}
  totnet_every1_6px: {recall: 0.4858, near: 0.629, far: 0.342, precision: 0.482, f1: 0.4839}
  yolov8x_640_iou50: {recall: 0.9471, near: 0.9933, far: 0.9032, overlap: 0.7535}
  yolov8x_1280_iou50: {recall: 0.9855, near: 0.996, far: 0.9757, overlap: 0.8706}
  dino_swinl_iou50: {recall: 0.9859, near: 0.9954, far: 0.9769, overlap: 0.8417}
  rfdetr_l_iou50: {recall: 0.9796, near: 0.9947, far: 0.9652, overlap: 0.8212}
  botsort_pose: {idf1: 0.8396, linked_idf1: 0.9002, switches: 304, fragments: 912}
  deep_ocsort_pose: {idf1: 0.8392, linked_idf1: 0.913, switches: 246, fragments: 956}
  strongsort_pp: {idf1: 0.9291, linked_idf1: 0.9282, switches: 187, fragments: 1014}
  strongsort_pp_pose: {idf1: 0.9288, linked_idf1: 0.93, switches: 190, fragments: 973}
  select_all_tracks: {precision: 0.528434, recall: 0.9839, others: 313566}
  select_image_2d: {precision: 0.673492, recall: 0.9249, others: 160245}
  select_court_raw_dwell: {precision: 0.999941, recall: 0.952, others: 20}
  select_court_standard: {precision: 0.999997, recall: 0.9403, others: 1}
artifacts:
  run_dir: knowledge/runs/run-i5086-validation-set
  tables: knowledge/runs/run-i5086-validation-set/results/tables.md
  manifest: knowledge/runs/run-i5086-validation-set/validation_set.json
  output_dir: /mnt/wsl/tennis-data/home/kamimura/projects/tennis-lab/.worktree-outputs/issue-5086-2d-limits/ball_detection/evaluate/i5086-validation-set
repro:
  commit: bba2002f5dceff15e5c0ce1ecd99cc26afef2d38
  branch: research/5086-validation-set
  command: knowledge/runs/run-i5086-validation-set/README.md の「再現」
parents: []
relations:
- {to: run-i5086-2d-limits, rel: supersedes, note: 論文の4表の対象を、シングルス4クリップから代表的な32クリップへ替えた。解像度の比較と公式テスト映像での照合は前回の結果を使い続ける}
- {to: run-i2634-player-selection-ablation, rel: contradicts, note: 軌跡の連結で選手の再現率が上がるという結果は、この検証セットでは再現しなかった（コートの領域はシングルスの幅からダブルスの幅に替わっている）}
- {to: run-i964-tracker-hybrids-r10-20260930, rel: contradicts, note: StrongSORT++に姿勢を加えた効果は、この検証セットでは見られなかった。前回の向上は4本中1本から出ていた}
papers: []
tags: []
---

## 考察 / Findings

論文付録A.1（#5086）の4表を、`data/tennis_multiview/matches` から選んだ32クリップ（ダブルス、シングルス、1人対2人の4条件、112映像）で測り直した。
検証セットの選び方、正解の作り方と確かさ、限界は [README](../../runs/run-i5086-validation-set/README.md)、全ての値は [tables.md](../../runs/run-i5086-validation-set/results/tables.md)、条件どうしの差の区間は [differences.md](../../runs/run-i5086-validation-set/results/differences.md)。

### ボール

- 奥側の検出率は TrackNet V2 14.3%、WASB 26.2%、TOTNet 34.2%（手前側は 50.7 / 61.3 / 62.9%）。奥の見逃しの 78.2 / 71.3 / 56.9% は0.25秒を超えて続く区間にあり、最長は3.9秒。
- F1は WASB が最も高い（55.1%、TOTNetより6.7ポイント高い）。奥側の検出率は TOTNet が最も高い（WASBより8.0ポイント高い）。必ず1点を出すTOTNetは適合率が低い。
- WASBの外れた予測48例のうち33例は、隣のコートや地面に止まった別の球だった。ただし、WASBの見逃しのうち別の場所への予測は27%で、残りは何も出力していない。TOTNetの外れた予測は40–79%（設置別）が画面の同じ場所に出続けている。
- 同じ球径（1080pで3–4画素）でも手前と奥で差がある（43.3 / 60.0 / 61.1% と 22.1 / 37.7 / 44.3%）。球径だけでは説明できない。原因は切り分けていない。

### 選手の検出・追跡・抽出

- 奥側の検出率は YOLOv8x（640）90.3%、YOLOv8x（1280）97.6%、DINO 97.7%、RF-DETR-L 96.5%。重なる場面では75–87%に下がる。
- IDF1は StrongSORT++ の2条件が約93%、BoT-SORT＋Pose と Deep OC-SORT＋Pose が約84%。姿勢を加えた差は −0.03ポイント（95%区間 −0.66–+0.50）で、効果は見られない。#964 の4クリップでの向上は1本（`video_001/clip_001`）だけから出ており、同じラリーの今回の映像では逆に下がった。
- コート内の滞在時間で選ぶと、非選手の誤採用は画像上の選別の160,245枠から20枠に減り、再現率は92.49%から95.20%に上がる。
- 標準の選び方（滞在時間＋軌跡の連結）の再現率は94.03%で、連結なしより1.17ポイント低い（95%区間 −2.14–−0.22）。失われた選手の枠22,505のうち、選別による除外が16,435、検出漏れが5,318、追跡漏れが752。
- 再現率を下げているのは、断片をつなぐ前に足元の跳びで軌跡を切る処理。これだけを止めると95.83%に上がる（+1.80ポイント、区間 +1.02–+2.71。誤採用は165枠）。つなぐ処理だけを止めると91.92%に下がる。選手の軌跡を切った187か所のうち167か所は、前後とも同じ選手だった。その前後で、検出した枠の下端は中央値21画素動き、投影した身体は4画素しか動いていない。奥のベースラインの中央では、縦1画素のずれが0.30–0.38 mに当たる。
- この切断は、後で多視点の対応付けがつなぎ直す前提で作られている。ここで測ったのは1視点の中の値で、多視点での回復は含まない。

### 次の実験

跳びのしきい値（前後0.25秒ずつの中央値で3 m）を奥行き方向の画素誤差に合わせて変え、この検証セットで再現率と誤採用を比べる。切らない場合の再現率は95.83%、誤採用は165枠。選び方を調整した後は、この32クリップを独立したテストとしては使えない。
