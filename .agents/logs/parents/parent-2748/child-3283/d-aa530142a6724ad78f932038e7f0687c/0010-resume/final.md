major 2件を修正し、[PR #3371](https://github.com/Motoki0705/tennis-lab/pull/3371) に push しました。完全な HEAD は `6fbb7a37a736ca761133ce7a56715ec85549f513` です。PR 本文の実行証拠も更新しました。

- **M1**　既存 V3 の候補判定を再生にも適用しました。高さ0.47 m で上昇中の60フレームに追加したバウンドでは、両境界で勝者・終端が保留されました。観測された第2バウンドでは引き続き確定しました。無介入で NPY 345件、ルール列69本、C14 の参照3ハッシュが一致し、B 系列19条件の観測・統計・採点も一致しました。 [B 系列の照合記録](https://github.com/Motoki0705/tennis-lab/blob/6fbb7a37a736ca761133ce7a56715ec85549f513/knowledge/runs/run-meiji-v6-error-propagation-pilot/b-invariance.json)
- **E 系列**　対照の接触 F1 は0.999から0.762、勝者確定は観測境界19点・既知境界17点から両方0点になりました。全15条件で勝者・終了原因の確定が0件となり、誤確定率は分母0で未定義です。ネット後のバウンドの欠落に加え、指定時刻での観測支持の不足を結論に反映しました。事前登録の JSON はバイト一致し、Markdown への `-B` 追記の理由も記録しました。 [修正前後の全条件表](https://github.com/Motoki0705/tennis-lab/blob/6fbb7a37a736ca761133ce7a56715ec85549f513/knowledge/runs/run-meiji-v6-error-propagation-pilot/README.md#事前登録からの逸脱)
- **M2**　上下限のみのセルを含めて算出可能率を計算し、Auto の第2サービス時ポイント勝率が **6/8 → 8/8（+25 pp）** と CSV・Markdown の両方に出ることを確認しました。 [確認表](https://github.com/Motoki0705/tennis-lab/blob/6fbb7a37a736ca761133ce7a56715ec85549f513/knowledge/runs/run-meiji-v6-error-propagation-pilot/decision-material.md)

関連テスト27件と pre-commit が通過しました。push 前の規約テストは287件が280.63秒で通過し、ノード184を含む knowledge 855ノードでエラー・警告0件でした。 [CI](https://github.com/Motoki0705/tennis-lab/actions/runs/47060221735) · [Knowledge library](https://github.com/Motoki0705/tennis-lab/actions/runs/47060221612)

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}