# E012 の最終 test

事前登録の採用条件を満たした。公式 `compare` も `adopt: true` だった。終端条件ありの M1 は 6/11 → 7/11 となり、M4 の4水準は各3 seed で保持率が上がった。無介入の M1〜M3 で失った正しい確定は両モードで0件だったため、非劣性の例外を適用せずに判定できた。

val の結果を見た後に、人間の承認で非劣性の例外を追加した。改訂した規則と候補は test を開く前に登録した。 [事前登録](https://github.com/Motoki0705/tennis-lab/blob/94b898e1e8639493185268269215916f5322f2b1/knowledge/research/match-sequence-confirmation/state.md#最終testの事前登録) ・ [合意の変更履歴](https://github.com/Motoki0705/tennis-lab/issues/3491#issue-body)

| 対象 | 実行コミット | 登録 | 採点出力 |
| --- | --- | --- | --- |
| 対照 | `8f0a000cd6501c2bf23d1c41e8c3b03bb2a35676` | [baseline-preregistration.json](../../../reports/match-sequence-confirmation-final-test/baseline-preregistration.json) | [baseline.json](../../../reports/match-sequence-confirmation-final-test/baseline.json) |
| E012 全有効 | `d181425fe286e4f97dfaca7537799ee08d66fa56` | [candidate-preregistration.json](../../../reports/match-sequence-confirmation-final-test/candidate-preregistration.json) | [candidate.json](../../../reports/match-sequence-confirmation-final-test/candidate.json) |

両方の作業ツリーをクリーンな状態で固定し、全69クリップを推定して V6 の test 11点を採点した。両モード、各14条件で、対照と候補はそれぞれ28条件の v2 採点を1回ずつ完了した。固定入口による B-control の v1 参考値も同じ実行に含まれる。 [対照の採点段階](../../../reports/match-sequence-confirmation-final-test/baseline-phases.jsonl) ・ [候補の採点段階](../../../reports/match-sequence-confirmation-final-test/candidate-phases.jsonl)

### 実行証拠

- ジョブ `20261205T041456Z_efb89a1c6865_e012-final-test-once` は終了値0、所要1,045.506秒。実行コマンドは `bash outputs/e012-test/run.sh outputs/e012-test`。実行時の `run.sh` の SHA-256 は `99ec595d4ef5cf57e97640462ad56eadfc878d2c2cd23b54c705ed8f648fd3e4`、`replay.py` は `eb26b64a56af7c69e1204de3f54621cf50181dae0cc12f20a83027d33a70efe5`。
- 固定の評価入口に `evaluate --terminal-mode unconstrained --terminal-mode match_complete --split test --candidate <baseline|E012> --players <C16> --terminal-reference <v2> --terminal-reference-sha256 <v2のSHA-256> --preregistration <登録JSON>` を渡した。候補は E012 の `flight_gap_replay._infer_with_bounds` を全有効のまま呼び、`--clip-policy one_point_per_clip` を渡した。軌道の観測誤差とサービスラインの余裕はそれぞれ 0.12 m、軌道残差加速度の上限は 800 m/s²、接触探索は ±3 フレーム、バウンド後の鉛直減速度の上限は 54.0 m/s²。
- V6 manifest の SHA-256 は `24d1c297f9a5e37a9eee461264036a31f0029fc4b1dbbc68bc3993c6a401c955`、C16 は `1f2f92dcf814bd502f10b1f1673e48fd9d2d9e282fe02bfb2160837af66ceff4`、終了原因 v2 は `897388b61f9dfcf609222979d429e2a6bf63e7973543ce8631ccbeab5723c654`。評価 JSON の全入力ハッシュは対照と候補で一致した。
- `.venv/bin/python -m src.tennis_scene.analytics.point_outcome.sequence.confirmation compare --baseline baseline.json --candidate candidate.json` の両モードの結果を保存した。採点行から再集計した正確定、誤確定、包含、および各 seed の M4 が公式出力と一致した。 [公式比較](../../../reports/match-sequence-confirmation-final-test/compare.json) ・ [事前登録の判定](../../../reports/match-sequence-confirmation-final-test/judgment.json) ・ [SHA-256 一覧](../../../reports/match-sequence-confirmation-final-test/SHA256SUMS)

## 観測

### 事前登録の4条件

| 条件 | 現行 `unconstrained` | 新版 `match_complete` |
| --- | --- | --- |
| 1. 主指標の改善 | 判定対象外。M1 は +1点、M4 は4水準の各3 seed で改善 | 達成。M1 は +1点、M4 は4水準の各3 seed で改善 |
| 2. 非劣性 | 達成。無介入の M1〜M3 の消失0件、M4 の平均差は最低 +16.67ポイント | 達成。無介入の M1〜M3 の消失0件、M4 の平均差は最低 +16.67ポイント |
| 3. 誤確定の非増加 | 達成。全条件・全項目で増加0、合計4 → 0件 | 達成。全条件・全項目で増加0、合計4 → 0件 |
| 4. 副指標 | 達成。無介入0件、劣化0件。正解のスコア包含11/11・経路接続ともに14/14条件。最大 978,516 KiB・18.89秒 | 達成。無介入0件、劣化0件。正解のスコア包含11/11・経路接続ともに14/14条件。最大 978,552 KiB・19.16秒 |

無介入と M4 の全劣化条件における全採点項目の誤確定は各モード4件減った。対照の誤確定4件は E4 ±2フレームで、seed 42・43・44 の順に1・1・2件だった。両モードで正解スコアの全点包含と経路接続はそれぞれ10/14 → 14/14条件。対照で未達だった4条件は E4 ±1 の seed 42 と、E4 ±2 の全3 seed で、包含は順に10/11、7/11、10/11、10/11 だった。

### 無介入の M1〜M3 と M4 の保持

両モードで同じ結果だった。数値は対照 → E012。

| 指標 | 正確定 | 新規正確定 |
| --- | --- | --- |
| M1 得点後スコア | 6/11 → 7/11 | `clip_043` |
| M2 勝者チーム | 8/11 → 8/11 | 0点 |
| M3 終了原因 v2 | 6/11 → 6/11 | 0点 |

| 劣化条件 | seed 42 | seed 43 | seed 44 | 保持率の平均差 |
| --- | --- | --- | --- | --- |
| B5 0.1% | 4/8 → 6/8 | 5/8 → 6/8 | 6/8 → 7/8 | +16.67ポイント |
| B5 0.25% | 1/8 → 6/8 | 2/8 → 5/8 | 2/8 → 7/8 | +54.17ポイント |
| E4 ±1フレーム | 0/6 → 6/6 | 0/6 → 6/6 | 0/6 → 6/6 | +100.00ポイント |
| E4 ±2フレーム | 0/6 → 6/6 | 0/6 → 6/6 | 0/6 → 6/6 | +100.00ポイント |

### 点別の変化

両モードの変化は一致した。全14条件を通じた条件×採点項目の件数を示す。クリップ・モード・条件ごとの新規正確定、保留に移った項目、誤確定と保留理由コードは点別一覧にある。 [点別一覧](../../../reports/match-sequence-confirmation-final-test/point-changes.json)

| クリップ | 新規正確定 | 保留への移行 | 誤確定 対照 → E012 |
| --- | ---: | ---: | ---: |
| `clip_004` | 124 | 0 | 0 → 0 |
| `clip_019` | 53 | 0 | 0 → 0 |
| `clip_027` | 92 | 0 | 0 → 0 |
| `clip_028` | 76 | 0 | 3 → 0 |
| `clip_037` | 114 | 0 | 0 → 0 |
| `clip_040` | 82 | 5 | 0 → 0 |
| `clip_043` | 117 | 0 | 0 → 0 |
| `clip_048` | 27 | 0 | 0 → 0 |
| `clip_053` | 82 | 3 | 0 → 0 |
| `clip_056` | 100 | 0 | 1 → 0 |
| `clip_064` | 6 | 0 | 0 → 0 |

無介入で `clip_043` の得点前後のスコアと得点遷移が正しく確定した。保留へ移った8件はすべて補助項目の点終了位置（`point_end_within_window`）。`clip_040` は B-control、E-control、B5 0.1% の全3 seed、`clip_053` は B-control、B5 0.1% と 0.25% の seed 44。これらの採点行の保留理由コードは空だった。対照の誤確定は `clip_028` の E4 ±2 全3 seed と `clip_056` の同 seed 44 の点開始位置（`point_start_within_window`）で、候補では4件とも正しく確定した。

### 条件ごとの計算資源

ピーク RSS は推定・採点の各子プロセスの最大値、壁時計は親が計った両処理の合計。数値は対照 → E012。両モード・全14条件で上限の 2 GiB・120秒以内だった。 [計時と RSS の未丸め値](../../../reports/match-sequence-confirmation-final-test/judgment.json)

| 条件 | 現行 RSS (KiB) | 現行 壁時計 (秒) | 新版 RSS (KiB) | 新版 壁時計 (秒) |
| --- | ---: | ---: | ---: | ---: |
| `B-control` | 1,003,956 → 952,496 | 18.01 → 17.01 | 1,003,716 → 952,788 | 17.34 → 16.32 |
| `B5-0.001-s42` | 1,021,256 → 966,364 | 18.23 → 17.81 | 1,020,668 → 966,080 | 18.02 → 17.86 |
| `B5-0.001-s43` | 1,023,012 → 966,332 | 18.06 → 17.73 | 1,022,948 → 966,416 | 18.35 → 17.50 |
| `B5-0.001-s44` | 1,018,588 → 965,160 | 18.27 → 17.73 | 1,018,580 → 965,412 | 18.20 → 17.72 |
| `B5-0.0025-s42` | 1,033,432 → 974,840 | 18.55 → 18.16 | 1,033,880 → 974,988 | 18.70 → 17.87 |
| `B5-0.0025-s43` | 1,039,620 → 978,516 | 18.81 → 18.07 | 1,039,812 → 978,552 | 19.05 → 18.08 |
| `B5-0.0025-s44` | 1,032,708 → 974,856 | 19.32 → 17.72 | 1,032,764 → 975,196 | 19.01 → 17.88 |
| `E-control` | 997,220 → 950,756 | 19.72 → 18.89 | 996,856 → 951,120 | 18.77 → 19.09 |
| `E4-1-s42` | 975,588 → 952,248 | 18.24 → 18.66 | 975,648 → 952,544 | 18.04 → 18.30 |
| `E4-1-s43` | 980,444 → 952,484 | 18.25 → 18.47 | 980,120 → 952,552 | 18.91 → 18.40 |
| `E4-1-s44` | 990,228 → 952,812 | 18.69 → 18.67 | 990,360 → 952,300 | 18.97 → 18.48 |
| `E4-2-s42` | 962,392 → 948,576 | 16.81 → 18.41 | 962,344 → 949,096 | 17.27 → 19.16 |
| `E4-2-s43` | 944,156 → 950,748 | 17.14 → 18.52 | 944,284 → 950,572 | 16.79 → 18.84 |
| `E4-2-s44` | 946,292 → 950,408 | 16.74 → 18.78 | 946,404 → 950,964 | 17.21 → 18.83 |

## 解釈

無介入の主指標を維持しながら、3D 欠測と接触時刻ずれの両方で勝者確定の保持が改善した。採否の根拠は事前登録済みの test 11点で得た。11点は今回の手法にとって未見であり、Phase 3 の C18・C20・C22・C23 の採点では使用済みだった。保持率の分母も B5 が8点、E4 が6点と小さい。
