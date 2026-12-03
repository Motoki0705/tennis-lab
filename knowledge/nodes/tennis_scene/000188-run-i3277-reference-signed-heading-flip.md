---
id: run-i3277-reference-signed-heading-flip
type: run
task: tennis_scene
sequence: 188
recorded_at: '2026-12-03'
title: 幾何参照に合わせた前後反転の仮計算と映像照合
issue: [3277, 3308]
provider: codex
date: '2026-12-03'
status: done
summary_impact: none
config:
  experiment_id: E012
  hypothesis: H010
  benchmark: multiview-v6
  split: val
  evaluation_manifest: run-i2743-player-motion-d0
  hypothetical_heading_rotation_deg: 180
  suspect_threshold_deg: 135
metrics:
  val_clips: 11
  suspected_intervals: 29
  suspected_rows: 89
  hypothetical_flipped_strong_rows: 29
  baseline_severe_135_frames: 22
  hypothetical_severe_135_frames: 0
  hypothetical_severe_135_delta_ci95_frames: [-40, -6]
  mesh_wrong_severe_135_frames: 11
  reference_wrong_severe_135_frames: 4
  undecided_severe_135_frames: 7
repro:
  commit: 0bc1cec7d843ad0b8a50dd12adebf127dd4b0989
  evaluation_commit: 9bdf7f649946b5942475cb6eb52db7cb39ac7c28
artifacts:
  run_dir: knowledge/runs/run-i3277-reference-signed-heading-flip
  output_dir: .worktree-outputs/parent-3277-issue-3308-e012/e012
parents:
- run-i2743-player-motion-d0
relations: []
papers: []
tags:
- meiji_4cam
- heading
---

## 評価条件

multiview-v6、D0 評価manifest の validation 11 clip。E002 の基準 replay と参照を再利用した。符号なしの胴体軸を顔で符号付けした参照に近い側へ向け、mesh の前方との差が135°以上の行を反転の疑いとした。強い参照の採点行を固定し、該当する29行だけ基準の heading を180°回す仮計算を実行した。配置 fit・再投影・ゲートは基準の値を保った。差の95%区間は clip 単位のペア付き bootstrap 1万回、seed 2855。 [診断手順](../../research/meiji-player-gap-heading/experiments/E012.md#変更と実行条件) · [D0 評価manifest](../../runs/run-i2743-player-motion-d0/evaluation-manifest.json)

## 観測

反転の疑いは29区間・89行で、強い参照との差が135°以上の22行をすべて含んだ。仮計算では22行から0行（差 −22、95%区間 [−40, −6]）、heading P95（clip 平均）は17.00394°から16.99031°（差 −0.01363°、95%区間 [−0.03061, −0.00235]）になった。 [仮計算の集計](../../runs/run-i3277-reference-signed-heading-flip/summary.json) · [clip 別の値](../../runs/run-i3277-reference-signed-heading-flip/scores.csv)

同期映像で29区間を照合すると、mesh の前後が誤りだったのは14区間、参照の符号が誤りだったのは9区間、判別できなかったのは6区間だった。強い参照で135°以上の22行の内訳は順に11・4・7行。判別できた23区間で、mesh と保存 GVHMR の向きの差の区間中央値は、mesh が誤った場合に58〜169°、参照が誤った場合に1〜17°だった。親は R02・R22・R15・R20 を映像で確認し、同じ判定を得た。 [映像と親の照合](../../research/meiji-player-gap-heading/experiments/E012.md#映像による判定worker-の見立てと親の確認)

## 解釈

参照に合わせて反転すると、採点に使う参照と修正の向きが循環する。仮計算の22行の改善には、映像で参照が誤りと分かった4行と判別不能な7行も入る。映像で確認できた正しい mesh を反転させるため、親は参照で符号を直す案を不採用とした。棄却の根拠は仮計算と映像確認であり、候補の replay を要する固定規則の判定値は未計測。保存 GVHMR と配置後の差を使う次の仮説 H012 を立てた。 [研究での判断](../../research/meiji-player-gap-heading/ledger.md) · [E012 の解釈](../../research/meiji-player-gap-heading/experiments/E012.md#解釈)

この観測は評価参照の限界と候補選択の根拠を示す。標準 pipeline の要約には、後続の採用候補の結果を反映する。診断スクリプトと数値表を保存した。映像と大きな中間表は `artifacts.output_dir` にあり SHA-256 は実行時の一覧にある。基準・参照の NPZ の所在と SHA-256 は入力目録を参照。TensorBoard はこの計測の対象外。 [G90F45](000190-run-i3277-gvhmr-local-refit-g90f45.md) · [診断の起動](../../runs/run-i3277-reference-signed-heading-flip/run.sh) · [入力目録](../../runs/run-i3277-reference-signed-heading-flip/input-sha256.json) · [出力 SHA-256](../../runs/run-i3277-reference-signed-heading-flip/output-sha256.txt)
