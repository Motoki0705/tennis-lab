---
id: run-i3495-confirmation-bounded-single-point
type: run
task: tennis_scene
sequence: 201
recorded_at: '2026-12-05'
title: 全試合 DP の欠測と時刻ずれに対する確定の改善（E012）
issue: [3491, 3495, 3523]
provider: codex
date: '2026-12-05'
status: done
summary_impact: updated
config:
  experiment: E012
  fixed_conditions_version: 4
  dataset: meiji_4cam/multiview-v6
  split_points: {train: 47, val: 11, test: 11}
  terminal_modes: [unconstrained, match_complete]
  adoption_rule: match-sequence-confirmation.v1
  adopted_sequence_rules: bounded_single_point
  clip_policy: one_point_per_clip
  flight_measurement_error_m: 0.12
  flight_residual_acceleration_mps2: 800.0
  detailed_service_line_error_m: 0.12
  contact_time_radius_frames: 3
  post_bounce_max_vertical_deceleration_mps2: 54.0
  degradation_seeds: [42, 43, 44]
metrics:
  test_points: 11
  test_m1_correct: 7
  test_m2_correct: 8
  test_m3_correct: 6
  test_wrong_fields_per_mode: 0
  test_connected_conditions_per_mode: 14
  test_conditions_per_mode: 14
repro:
  commit: d181425fe286e4f97dfaca7537799ee08d66fa56
  baseline_commit: 8f0a000cd6501c2bf23d1c41e8c3b03bb2a35676
  preregistration_commit: 94b898e1e8639493185268269215916f5322f2b1
parents:
- run-i3353-match-sequence
- run-i3494-terminal-cause-gt-v2
- run-i3449-sequence-error-propagation
relations:
- to: run-i3390-match-sequence-ablation
  rel: related
  note: C19 で全試合 DP の入力と制約を比較した。
- to: run-i3391-match-sequence-robustness
  rel: related
  note: C20 の強い誤観測への耐性は E010・E013 で検証した。
- to: run-i3392-match-sequence-analytics
  rel: related
  note: C21 の統計経路で E012 のチームスタッツを再生成した。
- to: run-meiji-v6-error-propagation
  rel: related
  note: C22 は球と接触列から下流へ伝わる誤差を測った先行評価。
papers: []
tags: []
---

## 採用と評価条件

研究 #3491 は、E012 を全試合 DP の規則 `bounded_single_point` として採用した。E012 は、欠測区間の位置の上界（E006）、1クリップ1得点の制約（E007）、サービスボックスの着地判定（E008）、接触時刻の区間照合（E009）の組み合わせ。除外したイベントも、欠測区間をまたぐ判定では起こりうる接触として扱う。 [取り込み #3523](https://github.com/Motoki0705/tennis-lab/issues/3523) · [PR #3527](https://github.com/Motoki0705/tennis-lab/pull/3527)

固定条件は #3491 の合意版4。明治 V6 の詳細注釈・C16 の選手観測・終了原因参照 v2 を使い、全69点を一つの試合として推定した。A は最初にサーブしたチームとし、train 47点で探索、val 11点で再現、test 11点で最終判定を行った。新版 `match_complete` で改善、現行 `unconstrained` で非劣性を判定し、両モードで誤確定・正解の包含と連結・計算資源を確認した。M4 は劣化前に確定した勝者 A/B の保持率で、B5 の欠測 0.1%・0.25% と E4 の時刻ずれ ±1・±2 フレームを seed 42・43・44 で測った。 [固定条件](https://github.com/Motoki0705/tennis-lab/issues/3491#指標) · [合意コメント](https://github.com/Motoki0705/tennis-lab/issues/3492#issuecomment-7419018431) · [baseline と入力ハッシュ](../../research/match-sequence-confirmation/baseline.md)

## train と val の根拠

| 無介入の比較 | M1 得点後スコア | M2 勝者 A/B | M3 終了原因 |
|---|---:|---:|---:|
| train・現行 | 28 → 30 / 47 | 34 → 34 / 47 | 25 → 26 / 46 |
| train・新版 | 30 → 32 / 47 | 34 → 34 / 47 | 25 → 26 / 46 |
| val・両モード | 5 → 5 / 11 | 5 → 5 / 11 | 4 → 3 / 11 |

train は両モードの全28条件で誤確定0件。B5 0.25% の勝者の保持は seed 順に 13・14・11 → 28・29・27 / 34、E4 ±2 は 0・0・0 → 25・25・24 / 25 で、`compare` は `adopt: true` だった。 [E012 の train 記録](../../research/match-sequence-confirmation/experiments/E012.md#観測train)

val は誤確定6 → 0件、E4 の全6条件で保持0/5 → 5/5、正解経路11/14 → 14/14条件と改善した。無介入で `clip_002` の終了原因が保留になり、事前の4条件のうち「正しい確定を失わない」が未達だった。E014 では E009 を外した場合だけ確定に戻った。train の確認ではサービスボックスの 3D 裏づけを外すとストレス条件で誤確定が1件増えたため、E012 の設定を維持した。 [E012 の val 記録](../../research/match-sequence-confirmation/experiments/E012.md#val-での再現の結果2026-12-05) · [E014 の原因調査](../../research/match-sequence-confirmation/experiments/E014.md)

val の結果を見た後、人間の判断「規則を改め E012 を test へ（推奨）」で非劣性に例外を追加した。M1〜M3 で失った正しい確定がすべて保留で、その合計が同じモードの無介入・M4 全条件で減った誤確定の合計より少ない場合に非劣性とする。変更後の規則と候補を test を開く前に登録した。 [固定条件の変更履歴](https://github.com/Motoki0705/tennis-lab/issues/3491#固定条件の変更履歴) · [最終 test の事前登録](../../research/match-sequence-confirmation/state.md#最終testの事前登録)

## 最終 test の判定

事前登録した baseline と E012 を、それぞれ1回、両モード各14条件で採点した。両モードで無介入の M1 は6 → 7/11、M2 は8/11、M3 は6/11だった。M4 は4水準すべてで3 seed とも保持が上がった。誤確定は各モードで4 → 0件、候補は各条件で正解を11/11点包含し、正解経路がつながる条件は各モードで10/14 → 14/14になった。候補の最大は 978,552 KiB・19.2秒だった。

`judgment.json` は登録した判定と公式判定の両方で採用（`registered_adopt` と `official_adopt` が `true`）、`compare.json` も test を `adopt: true` と判定した。新版の改善、現行の非劣性、両モードの誤確定と副指標の条件を満たした。非劣性の例外は両モードで `applied: false` だった。 [判定](../../reports/match-sequence-confirmation-final-test/judgment.json) · [公式比較](../../reports/match-sequence-confirmation-final-test/compare.json)

val と test の採点は E012 の実装者が担当した。test 11点は Phase 3 の C18・C20・C22・C23 でも採点に使われており、標本と M4 の分母が小さい。 [最終報告](../../research/match-sequence-confirmation/report.md#独立再現と最終-test)

### 最終 test の原本の SHA-256

登録ファイル・採点・判定・点別の差の原本を [比較の保存先](../../reports/match-sequence-confirmation-final-test/) から参照できる。 [SHA256SUMS](../../reports/match-sequence-confirmation-final-test/SHA256SUMS)

| ファイル | SHA-256 |
|---|---|
| `baseline-preregistration.json` | `a189093ff82dfe8b5c9d1cd3294933af3918cfdf0c9cc2e5b865a6d19532e4fc` |
| `candidate-preregistration.json` | `b4f74310a0158216bcc0a75dbc0c0e18692af1c32e5d0443f186fbab69c05e76` |
| `baseline.json` | `ca4af7f9221f2aabdb59fdb9f6639f2bf993d9b447ca520ddbd070cc5cf4241b` |
| `candidate.json` | `57a0a0e77c6dfca7c5e1a3952041476d67519feba2339702057f6f0edf986f7d` |
| `compare.json` | `718532ddfd51cec5264899022f6b8fb51a2a762a11611b50ec559dd368d4f270` |
| `baseline-phases.jsonl` | `63da1751a17cde52d8912b60a2d456943ce49bd2a21dfccf4291274dbdc6483b` |
| `candidate-phases.jsonl` | `cd5ec98ab56f5c326ac19f6a43ee3a88cba1ece7e65622f97f29657a438f4296` |
| `judgment.json` | `d33a348ecfeb28732f3f46aebe3807716767c7981218c3dd8380245e7361e31c` |
| `point-changes.json` | `14eeae39ae7f090d42eb50186fceb589e5a2dc0de2e88c4e9c55afd90abb5c6c` |
