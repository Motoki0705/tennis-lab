# merge&#95;gate.merge・merge&#95;gate.evaluation / 親 &#35;1893 の直接活動

結果 → 親の判断と理由 → 実際の行動 → 次の結果を、参照で辿る表示です。

反映範囲: このHEADの記録集合 4 件。記録時刻 2026-11-16T07:15:41.291386+00:00 〜 2026-11-16T07:18:56.753858+00:00。

公開待ち: このHEADのmain反映と、まだGitに無い非公開記録は `decision-log-status` で照合してください。ここでは未公開件数や最新状態を推測しません。

[上の階層](../README.md) · [親一覧](../../README.md)

4 記録 / 判断 0 件。失敗・拒否の結果: 2 件。未判断の結果: 2 件。親の確認未記録: 2 件。判断済み未実行の計画: 0 件。記録不足の最終報告: 0 件（結果イベント単位）。最終報告の観測対象外: 2 件（結果イベント単位）。

直近の観測（受入の判定とは別）: [結果 1226](README.md#record-f59caf99ac534cdea3819688ab532dc0) rejected / machine: merge&#95;gate.merge: auto&#95;merge=True / results: 8<br>[行動 1227](README.md#record-0c9fa0d47f294059afdeb334acc3a2f7) merge / 終了（成果受入とは別）

## 全記録の詳細

| 時刻・対象 | 結果 | 親の判断と理由 | 次の行動・実行状態 | 根拠 |
| --- | --- | --- | --- | --- |
| <a id="record-384864e5f40b44d5bdd9f107eb873b49"></a>[行動 1224](README.md#record-384864e5f40b44d5bdd9f107eb873b49)<br>2026-11-16T07:15:41.291386+00:00（記録時刻）<br>[親 &#35;1893](../README.md) / 親の直接活動 | [結果 1225](README.md#record-17cae7ae3cb84671b973c18ecf0ca679)、[結果 1226](README.md#record-f59caf99ac534cdea3819688ab532dc0) | 記録不足・判断: parent decision not recorded for this operation | merge&#95;gate.merge: requested<br>merge / 要求済み・実行未確認 | [記録本文](event-384864e5f40b44d5bdd9f107eb873b49.json)<br>次の記録: [結果 1225](README.md#record-17cae7ae3cb84671b973c18ecf0ca679)、[結果 1226](README.md#record-f59caf99ac534cdea3819688ab532dc0)、[行動 1227](README.md#record-0c9fa0d47f294059afdeb334acc3a2f7) |
| <a id="record-17cae7ae3cb84671b973c18ecf0ca679"></a>[結果 1225](README.md#record-17cae7ae3cb84671b973c18ecf0ca679)<br>2026-11-16T07:18:55.780533+00:00（記録時刻）<br>[親 &#35;1893](../README.md) / 親の直接活動 | merge&#95;gate.evaluation: pr=2192<br>判断: blocked<br>操作: blocked<br>状態: 記録値なし<br>理由: parent&#95;review&#95;not&#95;confirmed<br>rejected / machine<br>親の確認未記録<br>最終報告の観測対象外（記録された理由による）<br>前回との差: コード: 未確認 / 実行条件: 未確認 / 指示: 未確認 / 要件: 未確認 / 確認済み範囲: 未確認 | 未判断 | 判断待ち | [記録本文](event-17cae7ae3cb84671b973c18ecf0ca679.json)<br>根拠非公開・記録不足: capture&#95;source=merge&#95;gate.merge; artifact=evaluation; content&#95;sha256=7a99157cdc91caaf8ef5709250282f0e95f3fe4518fb369f07a451a32a29a83f; private evidence<br>前の記録: [行動 1224](README.md#record-384864e5f40b44d5bdd9f107eb873b49)<br>次の記録: [結果 1226](README.md#record-f59caf99ac534cdea3819688ab532dc0)、[行動 1227](README.md#record-0c9fa0d47f294059afdeb334acc3a2f7) |
| <a id="record-f59caf99ac534cdea3819688ab532dc0"></a>[結果 1226](README.md#record-f59caf99ac534cdea3819688ab532dc0)<br>2026-11-16T07:18:56.273809+00:00（記録時刻）<br>[親 &#35;1893](../README.md) / 親の直接活動 | merge&#95;gate.merge: auto&#95;merge=True<br>results: 8<br>rejected / machine<br>親の確認未記録<br>最終報告の観測対象外（記録された理由による）<br>前回との差: コード: 未確認 / 実行条件: 未確認 / 指示: 未確認 / 要件: 未確認 / 確認済み範囲: 未確認 | 未判断 | 判断待ち | [記録本文](event-f59caf99ac534cdea3819688ab532dc0.json)<br>根拠非公開・記録不足: capture&#95;source=merge&#95;gate.merge; artifact=command response; content&#95;sha256=04610cb14a597f8562dd3503d3cfea4487d32b1bf604eee082ff917cc7d7cbbd; private evidence<br>前の記録: [行動 1224](README.md#record-384864e5f40b44d5bdd9f107eb873b49)、[結果 1225](README.md#record-17cae7ae3cb84671b973c18ecf0ca679)<br>次の記録: [行動 1227](README.md#record-0c9fa0d47f294059afdeb334acc3a2f7) |
| <a id="record-0c9fa0d47f294059afdeb334acc3a2f7"></a>[行動 1227](README.md#record-0c9fa0d47f294059afdeb334acc3a2f7)<br>2026-11-16T07:18:56.753858+00:00（記録時刻）<br>[親 &#35;1893](../README.md) / 親の直接活動 | [結果 1225](README.md#record-17cae7ae3cb84671b973c18ecf0ca679)、[結果 1226](README.md#record-f59caf99ac534cdea3819688ab532dc0) | 記録不足・判断: parent decision not recorded for this operation | merge&#95;gate.merge: ended<br>merge / 終了（成果受入とは別） | [記録本文](event-0c9fa0d47f294059afdeb334acc3a2f7.json)<br>前の記録: [行動 1224](README.md#record-384864e5f40b44d5bdd9f107eb873b49)、[結果 1225](README.md#record-17cae7ae3cb84671b973c18ecf0ca679)、[結果 1226](README.md#record-f59caf99ac534cdea3819688ab532dc0) |

<details><summary>反映した記録と補助情報</summary>

- [結果 1225](README.md#record-17cae7ae3cb84671b973c18ecf0ca679)<br>時刻: 発生時刻: 未取得: source occurrence time unavailable / 受信時刻: 観測: 2026-11-16T07:18:55.780517+00:00 / 記録時刻: 2026-11-16T07:18:55.780533+00:00<br>補助情報（欠測と累積値を保持、加算なし）: 実効モデル: 未取得: not reported by this source / 実行秒数: 未取得: not reported by this source / 選択モデル: 未取得: not reported by this source / 使用量: 未取得: not reported by this source / 待機秒数: 未取得: not reported by this source
- [結果 1226](README.md#record-f59caf99ac534cdea3819688ab532dc0)<br>時刻: 発生時刻: 未取得: source occurrence time unavailable / 受信時刻: 観測: 2026-11-16T07:18:56.273794+00:00 / 記録時刻: 2026-11-16T07:18:56.273809+00:00<br>補助情報（欠測と累積値を保持、加算なし）: 実効モデル: 未取得: not reported by this source / 実行秒数: 未取得: not reported by this source / 選択モデル: 未取得: not reported by this source / 使用量: 未取得: not reported by this source / 待機秒数: 未取得: not reported by this source

</details>

