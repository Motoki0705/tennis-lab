# 明治 V6 の事実台帳で保留の由来を照合

明治 V6 の reviewed_sequence と Auto（oracle clip boundaries）について、同じ PostgreSQL 入力を由来欄の追加前後の実装で読み出した。入力には現行の whole-clip 得点規則、S3 ペア区間、S4 軌道フィット、#3783 で導入された試合ディレクトリ由来の参照を使用した。各構成は train 47、val 11、test 11 クリップ。test は件数を集計した。得点・終了原因・サーブの採点は train と val で行った。

## 結果

| 構成 | 保留 | 由来あり | 確定 | バイト一致した厳格セル | 一致した方針群 |
| --- | ---: | ---: | ---: | ---: | ---: |
| reviewed_sequence | 1,246 | 1,246 | 7,260 | 3,412 | 79 |
| auto | 3,104 | 3,104 | 3,757 | 3,304 | 66 |

- auto の保留は train 2,064件、val 575件、test 465件。由来の欠落は 0件。
- reviewed_sequence の保留は train 823件、val 199件、test 224件。由来の欠落は 0件。

`winner_and_score_causes` に、勝者、勝者ペア、得点前後スコアの原因別件数と独立参照による正解数・比較数・正解率を記録した。複数の原因を持つレコードは各原因に数えるため、原因別件数は単純合計できない。分母0の正解率は null とした。既存の `held_prediction_groups` は由来の軸と独立して比較し、同一方針で厳格・教師・実用の採用レコードと QA 除外集計を照合した。場面ファイルの版は `analytics_fact_audit_scenes.v1` で、対象の系列点は前後の点の得点・勝者候補を参照できる。 [比較結果](comparison.json)

train と val を合わせると、reviewed_sequence の勝者ペアの `near_line` は3件の予測のうち2件が正解だった。Auto の勝者の `contact_side_unknown` は保留8件のうち4件を独立参照と比較でき、3件が正解だった。局所勝者が確定し前後の系列から波及した得点後スコアは、比較できた reviewed_sequence 12件と Auto 14件で全件一致した。

人間が指摘した clip_029 の旧行を読み取り専用で投影し、`serve_restart_tracking_gap`、旧ルールの1本目フォールトと2本目結果不明、同費用の2遷移を親の試作と照合した。現行規則で取り込み直した同じ点は勝者ペアが確定した。 [旧行の照合結果](legacy-clip-029.json)

## 再現

[入力と実装のピン](receipts.json) に比較前後の Git SHA、V6 manifest、C16、ID、合成した outcome GT、ハッシュを記録した。確認済みの実行方法は次のとおり。

1. 実装 SHA の checkout で `DATA_ROOT`、ピンに一致する `C16_PLAYER`、新規の `TENNIS_WEB_DB_CONTAINER`、`TENNIS_WEB_DB_OWNER`、`OUT` を設定し、`bash scripts/prepare_meiji_v6_analytics.sh` を実行する。DB のポートと名前は `OUT/database.json`、reviewed と GT の参照 SHA は各 outcome-gt の receipt に記録される。
2. 記録ブランチの repo root で [repro.sh](repro.sh) を実行する。両 Git SHA が必要。`DATA_ROOT`、出力先の `OUT`、準備した DB の `DATABASE_URL_REVIEWED_V6` と `DATABASE_URL_AUTO_V6` を指定する。Auto DB には独立 GT も含む。両構成とも match context は1、GT は2、owner は1。スクリプトは DB 読み取り専用で2版を比較し、この記録の JSON と照合する。
