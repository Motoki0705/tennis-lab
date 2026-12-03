# 明治 V6 の全試合 DP の耐性

[C20 #3391](https://github.com/Motoki0705/tennis-lab/issues/3391) は、明治 V6 の系列観測を劣化させ、C15 とレビュー修正後の C18 の全試合 DP を比較する。同じ編集済み入力を両方式へ渡し、採点用の台帳・終端・サーブ参照は両推論の後で読む。劣化は13軸、2水準、3 seed。無劣化と統合用の対照を含め、各バッチ85条件を使う。 [事前登録](plan.md) · [機械用条件](conditions.json)

点の境界が消える劣化は、クリップをまたぐ隣接2点の観測窓を1つにする「境界統合」で測る。その間の未観測時間（7.34〜41.35秒）を欠測として保持する。同じ欠測を付けて区切りを残す対照を置く。点の終端時刻だけが欠ける条件は「終端時刻の欠測」。採点の単位は元の69クリップであり、統合された1つの点候補は開始側に一度だけ対応させる。サーブ試行は各接触の元時刻へ戻す。

## 開発の結果

85条件を元時刻順に推定し、train 47・val 11の採点を保存した。無劣化で勝者エンドの正しい確定は C15 が29/58、全試合 DP が38/58、得点後と正解遷移の包含は両項目とも10/58と58/58。無劣化 DP に対する80%の下限は勝者31件、包含は各47件。以下は train・val 合算で事前基準を満たした seed 数。通過した seed ではすべて C15 より正しい確定または包含が増えた。 [条件・方式・split 別の集計](development.csv)

| 劣化 | 弱 | 強 |
|---|---:|---:|
| クリップ内の点候補欠測 | 3/3 | 3/3 |
| クリップ全欠測・一様 | 3/3 | 0/3 |
| クリップ全欠測・連続 | 3/3 | 3/3 |
| サーブ試行欠落 | 0/3 | 0/3 |
| 勝者観測欠測 | 3/3 | 0/3 |
| 終了原因観測欠測 | 3/3 | 3/3 |
| 余分な境界 | 3/3 | 3/3 |
| 境界統合 | 3/3 | 3/3 |
| 終端時刻の欠測 | 3/3 | 3/3 |
| 勝者観測の矛盾 | 0/3 | 0/3 |
| サービス側の矛盾 | 3/3 | 3/3 |
| C16 の A/B 反転 | 2/3 | 0/3 |
| ID の誤再連結 | 3/3 | 2/3 |

全3 seed が通過したのは26水準中17水準。強い一様クリップ欠測、強いサーブ試行欠落、強い勝者観測欠測でも、全試合 DP は得点後と正解遷移を各58/58点で保持した。勝者の正しい確定はそれぞれ26–30、27–29、23–30件まで減った。強い勝者反転では確定した点の項目に8–15件の誤りがあり、正解遷移の包含は40–44/58点だった。統合と同じ欠測を付けた対照は、両水準の各 seed で表の判定3項目が統合条件と同数だった。

サーブ試行欠落の強・seed 42 では、val の `clip_029` で最初のサーブ `e001` の140–150フレームを欠測にした。全試合 DP は点の開始を保留する理由を残し、残存する `e008` の時刻で開始を出力して誤照合となった。勝者は保留し、得点後と正解遷移は候補に残した。勝者反転の強・seed 44 では、train の `clip_000` の `e007`（326フレーム）に結び付く勝者観測を反転した。接続経路はその観測を棄却せず、勝者エンドを誤確定した。

事前登録は `5213543fa66b8372b905094f5d81129471b3aea2`、開発実行は `38263fe78335a46ab148bf423b69e872f1246539`。85条件の内容ハッシュを照合した `batch.json` の SHA-256 は `a98c4a086393b6898dc594a2661877712e16c83e20dde3d6a83b983f01e6a0d3`。バッチは壁時計2,549.34秒・CPU 2,490.75秒。1条件の最大は壁時計48.87秒、ピーク RSS 1,585,696 KiB。集計の停止は元クリップ上で観測に対応する得点候補辺が空になった区間を起点の split に数える。候補数の p90 は順位 `ceil(0.9N)` の値で、候補0件を含む。

## 入力と実行

固定 V6 と C16 の `match-default.json` を使う。C16 は [候補の生成手順](../run-meiji-v6-player-observations/README.md#再現) にある `generate --identity match_default` で取得できる。バッチは入力ピン、事前登録コミット、実行コードを照合する。各条件の編集、元クリップの対応、推論後の採点、CPU 秒とピーク RSS を条件別の JSON へ保存する。

```bash
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
run=knowledge/runs/run-i3391-match-sequence-robustness
players=outputs/i3391-input/match-default.json
development=outputs/i3391-development
tl parent-local-jobs start --name i3391-development --cpu-slots 1 --memory-mib 2048 -- \
  .venv/bin/python -B "$run/run.py" batch --scope development \
  --players "$players" --output "$development"
```

`batch.json` で開発85条件の終了と収録ハッシュを確認し、次のコマンドで作る `selection.json` をコミットする。固定後は開発時と同じ入力ハッシュの85条件を1バッチで採点する。

```bash
.venv/bin/python -B "$run/run.py" freeze "$development"
git add "$run/selection.json"
git commit -m 'Freeze the match sequence robustness evaluation'
tl parent-local-jobs start --name i3391-final --cpu-slots 1 --memory-mib 2048 -- \
  .venv/bin/python -B "$run/run.py" batch --scope final \
  --players "$players" --output outputs/i3391-final
```

無劣化対照は、[C18 の固定出力](../run-i3353-match-sequence/README.md#固定出力から集計を復元) に対し、C15 と全試合 DP の採点 JSON をそれぞれ照合する。[照合ハッシュ](parity.json) は元ファイルのバイトを C18 の receipt と照合し、各方式のデータから計時だけを除いてキー順を固定した JSON の SHA-256。開発では開発の固定出力を使い、全 split の照合は固定後の対照で行う。

集計はバッチの全条件の JSON をそれぞれの保存ハッシュに照合して出力する。

```bash
.venv/bin/python -B "$run/report.py" "$development" outputs/i3391-development.csv
```
