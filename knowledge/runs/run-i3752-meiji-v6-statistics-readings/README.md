# 明治 V6 の台帳読み出しによる統計比較

`meiji_4cam/video_000` の69クリップを同じ専用 PostgreSQL スコープから読み出した。方針を導出する独立比較は train、方針と台帳の監査は train と val を対象にした。test の正誤は採点していない。比較元は [先行の保留採否](../run-i3737-meiji-v6-fact-hold-policy/README.md) が固定した `analytics_statistics.v18` の統計で、適用後は `analytics_statistics.v19` と `ledger_practical.v2` を使用した。全入力と出力の SHA-256 は [実行記録](receipts.json) にある。

## 統計セル

| 構成 | 厳格の一致 | 実用値が同じ | 実用値が変化 | 値あり→なし | 値なし→あり | 点単位の区間 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| reviewed_sequence | 3,412 / 3,412 | 2,725 | 656 | 0 | 31 | 294 |
| annotated_sequence | 3,304 / 3,304 | 2,210 | 436 | 8 | 650 | 296 |
| Auto | 3,344 / 3,344 | 2,278 | 9 | 18 | 1,039 | 304 |

厳格セルは比較元の世代 ID を共通にして、新旧の実用根拠を外した直列化バイトを比較した。全10,060セルで、値、区間、候補と分子・分母の件数、除外理由、根拠 ID を含めて一致した。実用値が変わった2,847セルのうち2,735セルで、実用集計に渡す採否を変更し、値が旧値に近づく事実群を確認した。比較には分子・分母と計測値の和も記録した。予測を持つ保留を群ごとに採用・除外し、スコアの消失では全 `reject` 群を同時に採用してから、1群ずつ外す検査も行った。実用値が消えた26セルのうち24セル（annotated_sequence 6、Auto 18）は、この操作で値が復帰する `reject` 群があった。残る2セルは annotated_sequence のチーム A とペア `["player_02","player_04"]` の `score.match_point_conversion_rate` で、旧分母の全4件・3件を `most_likely_path` が占めた。新集計で測定済みの `reject` 群を同時に採用しても両セルは復帰せず、事実群の原因は未確定。値が変わった105セルと値が現れた5セルも、この検査で原因群を特定できなかった。 区間は既知の実用分子・分母と評価条件が不明な点を使った上下限で、`lower_bound`・`upper_bound`・`unresolved_point_count` を保存する。構成別の内訳、原因群と値が消えたセルは [差分集計](summary.json) にある。

## 台帳と方針

reviewed_sequence では、開幕サーブとレビュー済みの点のスコアが結び付いた69点に `reviewed_opening_serve` の A/B 確定174件を得た。従来の区間保留14件は全体を置き換え、160件は確定できる部分を分割した。確定範囲外の区間を保持した結果、A/B の保留総数は421件から517件になった。この出典は開幕サーブで A/B を割り当てる監査参照と同じ出典として扱う。annotated_sequence と Auto にはこの確定を適用していない。

旧集計が継続プレーを根拠に採用した49接触は、両系列で台帳の `shot_outcome` の保留予測に結び付いた。実用の読み出しは同一出典の予測を未検証として採用し、今回の全出力では各系列50接触を数えた。終了原因に基づく10接触（reviewed_sequence）と13接触（annotated_sequence）は対象打球へ一意に結び付いた。先行方針で測定に基づく `relax`、`estimate`、`reject` の群は、再生成後も一致した。方針は監査時の統計モードに固定した。比較用の方針は各構成の [reviewed_sequence](reviewed_sequence-policy.json)、[annotated_sequence](annotated_sequence-policy.json)、[Auto](auto-policy.json) を参照する。

## 再現

[先行監査](../run-i3718-meiji-v6-fact-hold-audit/README.md) と同じ V6 資産と専用 DB を用意し、`receipts.json` の `implementation_head` の checkout で実行する。`DATABASE_URL_REVIEWED_V6` は所有チーム1・match context 1、`DATABASE_URL_AUTO_V6` は Auto の context 1 と参照の context 2 を持つ専用 URL を設定する。

```bash
export DATA_ROOT="$PWD/data"
export OUT=outputs/issue-3752/reproduce
bash "$RUN_DIR/repro.sh"
```

`RUN_DIR` には記録 checkout のこのディレクトリを指定する。再現は DB を読み取り専用で開き、監査・方針・3つの読み出し、全セルの比較 JSON と CSV、原因別集計、区間付きの率の一覧を `OUT` に生成して SHA-256 を照合する。既存の観測を比較しており、閾値の妥当性の再判定や本番データの更新の根拠には使っていない。
