# 全試合 DP の baseline

## 実行条件

2026-12-05 に #3490 の修正と PR #3502 の正式レビューを反映した `16c73a5be1147fadb89fbd0ad02cc0a50c4f6904` で2回測定した。V6 の全69クリップを推定し、train 47点と val 11点を採点した。両回の出力に test の集計欄やクリップ別採点が含まれないことを、V6 manifest の split に照らして確認した。 [正式レビュー](https://github.com/Motoki0705/tennis-lab/pull/3502#issuecomment-7428012442)・[固定条件](https://github.com/Motoki0705/tennis-lab/issues/3491#指標)

| 入力 | SHA-256 |
| --- | --- |
| V6 manifest | `24d1c297f9a5e37a9eee461264036a31f0029fc4b1dbbc68bc3993c6a401c955` |
| C16 `match-default.json` | `1f2f92dcf814bd502f10b1f1673e48fd9d2d9e282fe02bfb2160837af66ceff4` |
| 終了原因参照 v2 | `897388b61f9dfcf609222979d429e2a6bf63e7973543ce8631ccbeab5723c654` |
| 終了原因参照 v1 | `6e95776e4fb5aefbc3faa105898d2a65d32497842e59e87beb099c15d8abca02` |

実行時はリポジトリのルートで `c16_candidates` に固定 C16 候補、`analytics_overlay` に `uv.lock` と同版の依存を展開したパスを指定する。Python 3.11.15 を使い、各回で同じコマンドを実行した。 [C16 の再現](../../runs/run-meiji-v6-player-observations/README.md#再現)・[参照 v2 の作成](../../runs/run-i3494-terminal-cause-gt-v2/README.md)

```bash
test "$(git rev-parse HEAD)" = 16c73a5be1147fadb89fbd0ad02cc0a50c4f6904
export PYTHONPATH="$PWD:$analytics_overlay"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1
reference="data/tennis_multiview/processed/meiji_4cam/point_outcome_gt/terminal_cause_gt.v2.json"
for repetition in 1 2; do
  .venv/bin/python -m src.tennis_scene.analytics.point_outcome.sequence.confirmation evaluate \
    --terminal-mode unconstrained --terminal-mode match_complete \
    --split train --split val --candidate baseline --players "$c16_candidates" \
    --terminal-reference "$reference" \
    --terminal-reference-sha256 897388b61f9dfcf609222979d429e2a6bf63e7973543ce8631ccbeab5723c654 \
    > "report-$repetition.json"
  jq -S 'walk(if type == "object" then del(.resources) else . end)' \
    "report-$repetition.json" > "metrics-$repetition.json"
done
cmp metrics-1.json metrics-2.json
sha256sum metrics-{1,2}.json
```

## 観測

### 無介入の対照

| モード | Split | M1 得点後 | M2 勝者 A/B | M3 原因 v2 | 参考 M3 原因 v1 | 正解の包含 | 連結経路 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| 終端条件なし | train | 28/47 | 34/47 | 25/46 | 25/41 | 47/47 | あり |
| 終端条件なし | val | 5/11 | 5/11 | 4/11 | 4/11 | 11/11 | あり |
| 終端条件あり | train | 30/47 | 34/47 | 25/46 | 25/41 | 47/47 | あり |
| 終端条件あり | val | 5/11 | 5/11 | 4/11 | 4/11 | 11/11 | あり |

両モードで第1点の観測 e001 から A の開始エンドを +Y とした。M3 の参照は試合全体で68点。train の clip_006 は人間が確認した原因と得点台帳の勝者が食い違い、原因のみ採点対象から外した。両モードとも、対照は全採点項目で誤確定0、train・val の58点の正解が1本の経路でつながった。

### M4 の保持率

どちらのモードでも同じ結果だった。分母は対照で確定した点数、分子は劣化させても同じ値で確定した点数。B5 には無編集の対照、E4 には C23 の接触時刻を整列させた対照を使った。

| 劣化 | Seed | Train 勝者 A/B | Val 勝者 A/B | Train 勝者エンド | Val 勝者エンド |
| --- | ---: | ---: | ---: | ---: | ---: |
| B5 0.1% | 42 | 25/34 | 2/5 | 25/33 | 2/5 |
| B5 0.1% | 43 | 24/34 | 1/5 | 24/33 | 1/5 |
| B5 0.1% | 44 | 24/34 | 1/5 | 24/33 | 1/5 |
| B5 0.25% | 42 | 13/34 | 1/5 | 13/33 | 1/5 |
| B5 0.25% | 43 | 14/34 | 1/5 | 14/33 | 1/5 |
| B5 0.25% | 44 | 11/34 | 1/5 | 11/33 | 1/5 |
| E4 ±1フレーム | 42 | 0/25 | 0/5 | 0/24 | 0/5 |
| E4 ±1フレーム | 43 | 0/25 | 0/5 | 0/24 | 0/5 |
| E4 ±1フレーム | 44 | 0/25 | 0/5 | 0/24 | 0/5 |
| E4 ±2フレーム | 42 | 0/25 | 0/5 | 0/24 | 0/5 |
| E4 ±2フレーム | 43 | 0/25 | 0/5 | 0/24 | 0/5 |
| E4 ±2フレーム | 44 | 0/25 | 0/5 | 0/24 | 0/5 |

### 劣化入力の副指標

B5 の6条件と整列済みの E4 対照では両モードとも誤確定0、正解の包含は train 47/47・val 11/11。両 split の58点を同じ経路に載せられた。E4 の劣化条件も両モードで一致した。誤確定欄は項目別の件数で、1点で複数の項目が誤確定する場合がある。

| E4 | Seed | Train 包含・経路 | Val 包含・経路 | Train の誤確定 | Val の誤確定 |
| --- | ---: | --- | --- | --- | --- |
| ±1 | 42 | 46/47・なし | 11/11・あり | 開始時刻2、サーブ再試行番号1 | 0 |
| ±1 | 43 | 47/47・あり | 11/11・あり | 開始時刻1 | 0 |
| ±1 | 44 | 46/47・なし | 11/11・あり | 0 | 0 |
| ±2 | 42 | 38/47・なし | 11/11・なし | ゲーム終了1、得点後ゲーム数1、開始時刻4、得点後スコア1、サービスコート4、サーブ再試行番号1 | 開始時刻2 |
| ±2 | 43 | 42/47・なし | 11/11・なし | ゲーム終了1、開始時刻1 | サーブ再試行番号1 |
| ±2 | 44 | 38/47・なし | 11/11・なし | サーバーエンド1、サーバーチーム1、サービスコート2、試行ごとのサーバーエンド1 | 開始時刻2、サーブ再試行番号1 |

表にない項目は誤確定0。`開始時刻` は採点窓内かどうかの判定（`point_start_within_window`）。E4 ±2フレームでは val の各得点後スコアを個別に包含したが、すべてを載せられる経路はなかった。

### 計算資源と反復の照合

各回で対照を含めて14条件×2モード。条件ごとに推定と採点をそれぞれ新しい CPU プロセスで行った。条件別 RSS は2プロセスのピークの大きい方。条件別壁時計は、親が計った推定・採点プロセスそれぞれの起動から終了までの経過の合計。バッチ共通の読み込みは、観測・C16 候補が1回目1.873秒・2回目1.860秒、参照が1回目2.316秒・2回目2.037秒だった。

| 回 | モード | 最大ピーク RSS KiB | 最大条件壁時計 秒 |
| ---: | --- | ---: | ---: |
| 1 | 終端条件なし | 1,039,168（B5 0.25% seed 43） | 26.011（B5 0.25% seed 43） |
| 1 | 終端条件あり | 1,039,336（B5 0.25% seed 43） | 27.697（E4 対照） |
| 2 | 終端条件なし | 1,039,504（B5 0.25% seed 43） | 33.181（E4 ±1フレーム seed 44） |
| 2 | 終端条件あり | 1,039,184（B5 0.25% seed 43） | 32.517（B5 0.25% seed 42） |

全条件が 2 GiB・120秒以内。計測ジョブ `20261205T002830Z_f8a353976a01_issue3494-review-baseline` の経過時間は1,457.505秒、終了値0。`resources` を除いた採点出力は2回とも SHA-256 `c99954ef2defe6f6d85f05a53b6920895d9eefe4c1e094d2009fc87cb09c6577` でバイト一致した。レビュー前との比較用のコピーでは、実行版を示す `commit` を前回の `906711369f44eda5b7daba2f8cab1c4dfb644f0b` にそろえた。SHA-256 `db4600173dec4ed8d28859928812ffcc5dc0d4ac2bb4ca117ba3fe8d778ba3d1` で前回とバイト一致した。実行出力は `outputs/evaluation-prep/major-review/baseline-16c73a5be1147fadb89fbd0ad02cc0a50c4f6904/` にある。

`compare` に計時を含む1回目の出力を baseline、2回目の出力を候補として渡した。両 split・両モードで全主指標の非劣性が成立し、改善は0件。E4 の誤確定と、両 split の点を同時に通る得点経路が欠けた5条件が副指標の違反として出力された。

## 解釈

終端条件を入れると train の正しい得点後確定が28点から30点に増えた。val の M1、両 split の M2〜M4 は同じだった。終端条件は試合の終わり方を絞るが、この観測では3D欠測や接触の時刻ずれによる勝者確定の減少は変わらなかった。

C18 の主条件では A/B 勝者の確定は train・val とも0点で、得点後の正しい確定は train 3点・val 1点だった。第1点のサーブから A を固定した今回の終端条件なしでは、勝者 A/B が train 34点・val 5点、得点後が train 28点・val 5点になった。この比較には #3490 の取り込みに伴う実装差も含まれる。両モードと A/B 規約はここで固定した基準であり、研究ループではこの基準からの変化を数える。 [C18 の項目別集計](../../runs/run-i3353-match-sequence/review/facts.csv)
