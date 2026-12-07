統計とショット・サーブ明細の採否を、同じ事実台帳の読み出しに統合しました。両 PR は `main` 向けの ready 状態です。

- 実装 `4057ef0cd8d23c021d67a302e4cf71e52fe953c2` [PR #3799](https://github.com/Motoki0705/tennis-lab/pull/3799)
- 記録 `9d330813103710b4d7be523ff6a37dcf4b8152b5` [PR #3800](https://github.com/Motoki0705/tennis-lab/pull/3800)

| 明治 V6 の構成 | 厳格の一致 | 実用値が同じ | 実用値が変化 | 値あり→なし | 値なし→あり | 区間付きの率 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| reviewed_sequence | 3,412 | 2,725 | 656 | 0 | 31 | 294 |
| annotated_sequence | 3,304 | 2,210 | 436 | 8 | 650 | 296 |
| Auto | 3,344 | 2,278 | 9 | 18 | 1,039 | 304 |

厳格統計は全10,060セルでバイト一致しました。実用値が消えた26セルはすべて `reject` の群に結び付き、894セルに区間と未確定点数を保存しました。統計側に残した判定は、分母の母集団、条件への所属、重複観測、結果に依存する根拠の対称性、ゲームと得点機会、強制ミス・ラリー被覆・位置指標の条件です。[判定を残した理由](https://github.com/Motoki0705/tennis-lab/blob/4057ef0cd8d23c021d67a302e4cf71e52fe953c2/src/tennis_scene/analytics/README.md#regenerate-statistics-and-inspect-a-cell)

Python 回帰1,030件、実装の push 前規約418件、frontend 182件、型検査、Chromium 5件が通過しました。`kg_validate.py`、`kg_repro_paths.py`、記録の規約191件、固定入力からの再現も通過しました。OpenAPI の差分は任意フィールドと版・出典語彙の追加です。旧 Auto の両明細は軌道の出典欠測で HTTP 500 だったため、旧行との比較はできませんでした。変更後はショット343件・サーブ82件を返し、集計との照合が通りました。

| 出力 | SHA-256 |
| --- | --- |
| [厳格比較](https://github.com/Motoki0705/tennis-lab/blob/4057ef0cd8d23c021d67a302e4cf71e52fe953c2/outputs/issue-3752/validated-ledger-v6-comparison/ab-parity-summary.json) | `0fc0a5088df8dca9232d369d35048f1ce209672453d4584b3e6c670d2f268e20` |
| [実用差分 JSON](https://github.com/Motoki0705/tennis-lab/blob/4057ef0cd8d23c021d67a302e4cf71e52fe953c2/outputs/issue-3752/practical-v6-diff/practical-summary.json) | `89cd666545d3cf5741937ce05e79fdf7816696be10a558af3ea0c4727cc5bb0b` |
| [全セル CSV](https://github.com/Motoki0705/tennis-lab/blob/4057ef0cd8d23c021d67a302e4cf71e52fe953c2/outputs/issue-3752/practical-v6-diff/practical-cell-diff.csv) | `fe30184b81f07074493112e820e1b769d4f3b4580824600706a2550c647c1de0` |
| [Web 明細・セル差分](https://github.com/Motoki0705/tennis-lab/blob/4057ef0cd8d23c021d67a302e4cf71e52fe953c2/outputs/issue-3752/web-v6-diff.json) | `e722aa43d70a000d0913e592adc994d8ad2a6584ee74a6531ae54003228efe75` |

PARENT_RESULT {"schema_version":2,"state":"done","wait":null,"pr":3799,"head":"4057ef0cd8d23c021d67a302e4cf71e52fe953c2","verification":[{"status":"passed","summary":"明治V6の3構成の厳格10,060セルがバイト一致。実用値の消失26セルをrejectに照合し、894セルの区間と未確定点数を再現した。"},{"status":"passed","summary":"Python回帰1,030件、push前規約418件、frontend 182件、型検査、Chromium 5件。V6の全3構成でAPIと明細照合が通過した。"},{"status":"passed","summary":"記録PR #3800 HEAD 9d330813103710b4d7be523ff6a37dcf4b8152b5 で、kg_validate、kg_repro_paths、規約191件と固定入力からの再現が通過した。"}]}