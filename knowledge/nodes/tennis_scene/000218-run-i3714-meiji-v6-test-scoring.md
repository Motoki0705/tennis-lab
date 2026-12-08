---
id: run-i3714-meiji-v6-test-scoring
type: run
task: tennis_scene
sequence: 218
recorded_at: '2026-12-08'
title: 固定した保留方針による明治 V6 の test の1回限りの採点
issue: 3714
provider: claude
status: done
summary_impact: updated
config:
  dataset: meiji_4cam/video_000
  manifest_sha256: 24d1c297f9a5e37a9eee461264036a31f0029fc4b1dbbc68bc3993c6a401c955
  configurations: [reviewed_sequence, auto]
  scored_splits: [train, val, test]
  policy_thresholds: {relax_min_accuracy: 0.9, reject_below_accuracy: 0.7, min_comparisons: 10}
  policy_sha256:
    reviewed_sequence: ba007ffac10110cd597a6a843cd5b8a85748513eb9a748d97e828b9d18e93baa
    auto: 6948d5a1cee6442b212740f8ce948738227e2ef1dcd64d4db023cc8a1c2a250b
metrics:
  test_confirmed:
    reviewed_sequence: {confirmed: 1140, checked: 236, wrong: 0}
    auto: {confirmed: 578, checked: 217, wrong: 0}
  test_held_prediction:
    reviewed_sequence: {held: 224, checked: 13, correct: 10}
    auto: {held: 449, checked: 89, correct: 86}
  test_readings:
    reviewed_sequence:
      strict: {adopted: 1140, checked: 236, wrong: 0}
      teacher: {adopted: 1145, checked: 241, wrong: 2}
      practical: {adopted: 1234, checked: 249, wrong: 3}
    auto:
      strict: {adopted: 578, checked: 217, wrong: 0}
      teacher: {adopted: 687, checked: 298, wrong: 2}
      practical: {adopted: 708, checked: 306, wrong: 3}
artifacts:
  run_dir: knowledge/runs/run-i3714-meiji-v6-test-scoring
  report: knowledge/runs/run-i3714-meiji-v6-test-scoring/README.md
  summary: knowledge/runs/run-i3714-meiji-v6-test-scoring/measured/summary.json
repro:
  commit: c22e5708c31befde5fb0b427cbb090753d3e8b6d
  command: 'bash knowledge/runs/run-i3714-meiji-v6-test-scoring/repro.sh'
parents:
- run-i3808-meiji-v6-remeasurement
- run-i3737-meiji-v6-fact-hold-policy
relations: []
papers: []
tags: []
---

## 考察 / Findings

train から導出して固定した保留方針で、明治 V6 の test 11クリップを1回だけ採点した。確定した事実の誤りは、`reviewed_sequence` で照合236件中0件、`auto` で217件中0件。test の11点の勝者は `reviewed_sequence` で9点、`auto` で5点が確定し、すべて得点台帳と一致した。

教師の読み出しには、方針が確定に戻したスコアの保留から、各構成で2件（同じ1点の得点前と得点後）の誤りが入った。`reviewed_sequence` の該当の群は test で 3/5、`auto` は 10/12。train では 24/25 と 46/48 だった。test の照合件数は方針の最小件数より少なく、方針の良否は結論できない。`auto` の接触の種類を確定に戻す群は test で 69/69。

test の結果で方針を変えると test は検証データでなくなる。方針を見直す場合は別の試合のデータで検証する。採点は DB の予約により再実行できない。 [記録](../../runs/run-i3714-meiji-v6-test-scoring/README.md)
