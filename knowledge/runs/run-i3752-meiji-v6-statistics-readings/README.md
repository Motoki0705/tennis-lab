# 明治 V6 の台帳読み出しによる統計比較

`meiji_4cam/video_000` の69クリップを同じ専用 PostgreSQL スコープから読み出した。比較元は統合した main `bb65d0a7fb6590872e0cf3b487cb14f4db5ba308` の `analytics_statistics.v18`。比較先は `analytics_statistics.v19` と `ledger_practical.v2`。両方とも同じ保存済み S4 観測を読み、監査は train と val の範囲で行った。 [実行記録と SHA-256](receipts.json)

## 統計セル

| 構成 | 厳格の一致 | 実用値が同じ | 実用値が変化 | 値あり→なし | 値なし→あり | 点単位の区間 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| reviewed_sequence | 3,412 / 3,412 | 2,725 | 656 | 0 | 31 | 294 |
| annotated_sequence | 3,304 / 3,304 | 2,243 | 406 | 4 | 651 | 296 |
| Auto | 3,344 / 3,344 | 2,278 | 9 | 18 | 1,039 | 304 |

厳格統計は世代 ID を揃え、実用推定の欄を除いたセルの直列化バイトを比較した。全10,060セルで値・区間・候補件数・分子・分母・除外理由・根拠 ID が一致した。主要な率894セルの上下限は、採用済みの実用分子・分母と、確定していない点の件数から計算した。

実用値に差のある2,814セルのうち2,692セルは、予測を持つ保留の群ごとに採否を変えて再集計すると、比較元の値に近づくか値が復帰した。残る122セルは、実際に集計したサンプルを ID で前後照合し、分子 ID の集合、分母件数、計測値の和から両版の値を再現した。reviewed_sequence の58セルと annotated_sequence の64セルが該当する。 [原因別集計](summary.json)

[値が消えた全22セルの表](disappeared-cells.csv) に、前後の分子・分母と、外れたサンプルの ID と理由を記録した。Auto の18セルは、勝者や得点前後スコアの `reject` 群を再集計で採用すると値が復帰した。annotated_sequence の4セルは、ペアのサービス・リターンゲーム獲得率と、選手のブレークポイント阻止率、ペアのゲームポイント獲得率。ゲーム境界の保留、ゲーム境界かスコアの保留、実際の得点機会ではない点の除外により、順に分母が1→0、1→0、2→0、4→0になった。この4セルで値が復帰する方針群はなかった。

## 台帳と方針

統計モードごとに train・val の台帳を監査し、方針を導出した。系列の統計生成は `statistics_mode` を持たない #3737 の旧方針を拒否する。標準 `build-v6.sh` では、`--prepare` で用意した監査入力から、新しい S4 当てはめを含むデプロイ用 reviewed_sequence の方針を作る。 [標準構築の手順](../../../src/tennis_web/deployment/README.md) · [reviewed_sequence の比較用方針](reviewed_sequence-policy.json) · [annotated_sequence の比較用方針](annotated_sequence-policy.json) · [Auto の比較用方針](auto-policy.json)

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
