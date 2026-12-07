明治 V6 の厳格統計は、3構成の全10,060セルが変更前とバイト一致しました。台帳を再監査した結果、`relax`・`estimate`・`reject` の群に増減はありません。

| 構成 | 一致セル数 | 台帳の確定に追加 |
|---|---:|---|
| `reviewed_sequence` | 3,412 | A/B 174区間、ショット結果129件、終了原因4件 |
| `annotated_sequence` | 3,304 | ショット結果129件、終了原因3件 |
| Auto | 3,344 | 終了原因3件 |

reviewed_sequence の A/B は69点に対応し、既存の保留14区間を置き換え、160区間を分割しました。旧実用集計が使っていたプレー継続49接触は両 sequence 構成で未検証の推定として読めます。終了原因をショットに結び付けた10件と13件は、すべて対象を一意に特定できました。

Analytics・Web backend の回帰テスト997件、frontend の179件、型検査、pre-commit の Ruff・mypy が通過しました。現時点の OpenAPI 差分は `lowerBound`、`upperBound`、`unresolvedPointCount` の任意3フィールドです。統計側に残した判断は、分母と重複排除、条件別の所属、確認経路の対称性、ゲームと得点機会の成立条件、別入力を使う指標の集計条件です。[analytics README](https://github.com/Motoki0705/tennis-lab/blob/623898cb0efe8aa8c5d0820a2752d8787d41cce0/src/tennis_scene/analytics/README.md#L522)

**親に判断をお願いします。** `[local path]`・`[local path]` の明細生成にも統計と同じ世代・方針の台帳読み出しを使い、frontend の出典照合と表示ラベルを更新するところまで、Web の変更範囲に含めてよいでしょうか。デモの A 側フォアハンドでは、集計値を保ったまま出典キー1種（14件分）を変更するだけで、集計と明細の一致検査がショット画面の読み込みを止めました。[再現結果](https://github.com/Motoki0705/tennis-lab/blob/623898cb0efe8aa8c5d0820a2752d8787d41cce0/outputs/issue-3752/web-source-contract-probe.json)

`codex/parent-3714-issue-3752-primary` の HEAD は `623898cb0efe8aa8c5d0820a2752d8787d41cce0` です。旧実用集計の撤去と置き換え、実用のセル別・原因別比較、実装PRと記録PRは未完了です。厳格比較と台帳監査の集計 JSON の SHA-256 は `4e6504e1831c89ddb460dcc4c18d8e6e180a87b440735543677ed428e95d0db8` です。[集計 JSON](https://github.com/Motoki0705/tennis-lab/blob/623898cb0efe8aa8c5d0820a2752d8787d41cce0/outputs/issue-3752/strict-v6-receipt.json) · [子 issue の検証記録](https://github.com/Motoki0705/tennis-lab/issues/3752#issuecomment-7484143712)

PARENT_RESULT {"schema_version":2,"state":"needs_parent","wait":null,"pr":null,"head":"623898cb0efe8aa8c5d0820a2752d8787d41cce0","verification":[{"status":"passed","summary":"明治 V6 の厳格統計10,060セルがバイト一致。台帳監査で方針判定群の増減なし"},{"status":"passed","summary":"Analytics・Web backend 997件、frontend 179件、型検査、pre-commit に合格。OpenAPI は任意3フィールドの追加のみ"},{"status":"passed","summary":"集計だけの出典語彙変更で既存ショット画面の明細照合が失敗することを再現"},{"status":"not_run","summary":"台帳に切り替えた実用統計のV6比較と knowledge 検証は Web の変更範囲の判断待ち"}]}