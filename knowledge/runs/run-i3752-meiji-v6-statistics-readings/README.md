# 明治 V6 の台帳読み出しによる統計比較

`meiji_4cam/video_000` の69クリップを同じ専用 PostgreSQL スコープから読み出した。方針を導出する独立比較は train、方針と台帳の監査は train と val を対象にした。test の正誤は採点していない。比較元は [先行の保留採否](../run-i3737-meiji-v6-fact-hold-policy/README.md) が固定した `analytics_statistics.v18` の統計で、適用後は `analytics_statistics.v19` と `ledger_practical.v2` を使用した。全入力と出力の SHA-256 は [実行記録](receipts.json) にある。

## 統計セル

| 構成 | 厳格の一致 | 実用値が同じ | 実用値が変化 | 値あり→なし | 値なし→あり | 点単位の区間 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| reviewed_sequence | 3,412 / 3,412 | 2,725 | 656 | 0 | 31 | 294 |
| annotated_sequence | 3,304 / 3,304 | 2,233 | 413 | 8 | 650 | 296 |
| Auto | 3,344 / 3,344 | 2,278 | 9 | 18 | 1,039 | 304 |

厳格セルは比較元の世代 ID を共通にして、実用根拠を外した直列化バイトを比較した。全10,060セルで値、区間、候補と分子・分母の件数、除外理由、根拠 ID が一致した。主要な率894セルの上下限は既知の実用分子・分母と評価条件が不明な点から求めた。

実用値に差のある2,824セルのうち2,688セルは、予測を持つ保留の群ごとに採否を変える再集計で、旧値に近づくか値が復帰した。スコアの消失では `reject` 群の同時採用と、そこから1群ずつ外す再集計を行った。値が消えた26セルのうちAuto の18セルは、この操作で値が復帰する `reject` 群があった。

残る136セルでは、前後の集計が実際に読んだサンプルを ID で照合した。分子 ID の集合、分母、平均の計測値の和から両版の値が再現できることを確かめた。分子・分母が変わったサンプルの ID、採用・保留・除外の理由は各セルの `population_delta` に記録した。

- reviewed_sequence の58セルは分母にサンプルが加わった。着弾判定・接触や打者の帰属の保留が解けたショットと、旧版で `serve_number_depends_on_own_result` などで除外されたサーブ点を含む。
- annotated_sequence の78セルは追加32、除外44、両方2セル。着弾や帰属の保留が解けた打球が入る一方、旧系列の `most_likely_path` が数えたゲーム・得点機会は、ゲームの連続性、スコア、勝者などの保留で分母から外れた。
- 実用値が消えた annotated_sequence の8セルでは、旧系列のゲーム・得点機会がゲーム区切りやスコアの保留などで分母から外れた。マッチポイント獲得率の2セルでは、チーム A の点66・67・68・69と、ペア `["player_02","player_04"]` の点66・68・69が `game_boundaries_or_score_unavailable` で保留になり、分母が4→0と3→0になった。これら8セルを `reject` 由来には計上していない。

[集計](summary.json) の `causes` は採否を変えた再集計で確認した事実群、`population_changes` は残るセルのサンプルの採否理由と件数を示す。全セル一覧、CSV、894セルの区間一覧は再現時に `comparison/` に出力する。

## 台帳と方針

reviewed_sequence では、開幕サーブとレビュー済みの点のスコアが結び付いた69点に `reviewed_opening_serve` の A/B 確定174件を得た。従来の区間保留14件は全体を置き換え、160件は確定できる部分を分割した。確定範囲外の区間を保持した結果、A/B の保留総数は421件から517件になった。この出典は開幕サーブで A/B を割り当てる監査参照と同じ出典として扱う。annotated_sequence と Auto にはこの確定を適用していない。

旧集計が継続プレーを根拠に採用した49接触は、両系列で台帳の `shot_outcome` の保留予測に結び付いた。実用の読み出しは同一出典の予測を未検証として採用し、今回の全出力では各系列50接触を数えた。終了原因に基づく10接触（reviewed_sequence）と13接触（annotated_sequence）は対象打球へ一意に結び付いた。#3798 の同率候補の扱いを取り込んだ後は、同率の経路間で一致しない予測を両系列で保留にするため、勝者・勝者ペア・得点前後のスコアの `reject` 群が各4つ消えた。Auto の測定済み方針群と判定閾値は維持された。方針は監査時の統計モードに固定した。系列の統計生成は `statistics_mode` のない #3737 の方針を拒否する。標準の `build-v6.sh` には、デプロイ用の入力と同じ来歴・同じモードで監査した reviewed_sequence 方針を渡す。入力の来歴が変わった場合は `build-v6.sh --prepare` で監査用の入力を用意する。比較用の方針は各構成の [reviewed_sequence](reviewed_sequence-policy.json)、[annotated_sequence](annotated_sequence-policy.json)、[Auto](auto-policy.json) を参照する。

## 再現

[先行監査](../run-i3718-meiji-v6-fact-hold-audit/README.md) と同じ V6 資産と専用 DB を用意し、`receipts.json` の `implementation_head` の checkout で実行する。`DATABASE_URL_REVIEWED_V6` は所有チーム1・match context 1、`DATABASE_URL_AUTO_V6` は Auto の context 1 と参照の context 2 を持つ専用 URL を設定する。

```bash
export DATA_ROOT="$PWD/data"
export OUT=outputs/issue-3752/reproduce
bash "$RUN_DIR/repro.sh"
```

`RUN_DIR` には記録 checkout のこのディレクトリを指定する。再現は DB を読み取り専用で開き、監査・方針・3つの読み出し、全セルの比較 JSON と CSV、原因別集計、区間付きの率の一覧を `OUT` に生成して SHA-256 を照合する。既存の観測を比較しており、閾値の妥当性の再判定や本番データの更新の根拠には使っていない。

## 固定済み test 方針の入力照合

再現コマンドは #3737 の旧方針を使う2構成の入力照合も実行する。台帳と全入力を固定方針に照合し、予約トランザクションの開始直前で停止する。reviewed_sequence の台帳は `83c20a845e1b80edc66549c07bbd94d94fd6f6bc3bf6bdba4143998d46d871d6`、Auto は `338a3d3a35df69ce6bce17355f17d8096da9efdfc366a09b38a5ed360c5fd6ed` に一致した。予約と test の正誤の採点は実行しない。
