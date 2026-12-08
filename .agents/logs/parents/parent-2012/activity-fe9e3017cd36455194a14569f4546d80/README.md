# merge&#95;gate.merge・merge&#95;gate.evaluation / 親 &#35;2012 の直接活動

結果 → 親の判断と理由 → 実際の行動 → 次の結果を、参照で辿る表示です。

反映範囲: このHEADの記録集合 4 件。記録時刻 2026-11-14T09:20:43.442663+00:00 〜 2026-11-14T09:29:34.592412+00:00。

公開待ち: このHEADのmain反映と、まだGitに無い非公開記録は `decision-log-status` で照合してください。ここでは未公開件数や最新状態を推測しません。

[上の階層](../README.md) · [親一覧](../../README.md)

4 記録 / 判断 0 件。失敗・拒否の結果: 0 件。未判断の結果: 3 件。親の確認未記録: 3 件。判断済み未実行の計画: 0 件。記録不足の最終報告: 0 件（結果イベント単位）。最終報告の観測対象外: 3 件（結果イベント単位）。

直近の観測（受入の判定とは別）: [結果 84](README.md#record-5c551c2708a2447fbe42a7243faace23) success / machine: merge&#95;gate.merge&#95;result: pr=2014 / 判断: 記録値なし / 操作: 記録値なし<br>[行動 81](README.md#record-8228e026dc274728a03a17ea47320669) merge / 要求済み・実行未確認

## 全記録の詳細

| 時刻・対象 | 結果 | 親の判断と理由 | 次の行動・実行状態 | 根拠 |
| --- | --- | --- | --- | --- |
| <a id="record-8228e026dc274728a03a17ea47320669"></a>[行動 81](README.md#record-8228e026dc274728a03a17ea47320669)<br>2026-11-14T09:20:43.442663+00:00（記録時刻）<br>[親 &#35;2012](../README.md) / 親の直接活動 | [結果 82](README.md#record-66d13d4ce00e4ccc991c0499700e1b16)、[結果 83](README.md#record-2fe60f07cdb94d8dbb638354c0ceee29)、[結果 84](README.md#record-5c551c2708a2447fbe42a7243faace23) | 記録不足・判断: parent decision not recorded for this operation | merge&#95;gate.merge: requested<br>merge / 要求済み・実行未確認 | [記録本文](event-8228e026dc274728a03a17ea47320669.json)<br>次の記録: [結果 82](README.md#record-66d13d4ce00e4ccc991c0499700e1b16)、[結果 83](README.md#record-2fe60f07cdb94d8dbb638354c0ceee29)、[結果 84](README.md#record-5c551c2708a2447fbe42a7243faace23) |
| <a id="record-66d13d4ce00e4ccc991c0499700e1b16"></a>[結果 82](README.md#record-66d13d4ce00e4ccc991c0499700e1b16)<br>2026-11-14T09:25:42.128161+00:00（記録時刻）<br>[親 &#35;2012](../README.md) / 親の直接活動 | merge&#95;gate.evaluation: pr=2014<br>判断: merge<br>操作: eligible<br>状態: 記録値なし<br>理由: なし（空の一覧）<br>success / machine<br>親の確認未記録<br>最終報告の観測対象外（記録された理由による）<br>前回との差: コード: 未確認 / 実行条件: 未確認 / 指示: 未確認 / 要件: 未確認 / 確認済み範囲: 未確認 | 未判断 | 判断待ち | [記録本文](event-66d13d4ce00e4ccc991c0499700e1b16.json)<br>根拠非公開・記録不足: capture&#95;source=merge&#95;gate.merge; artifact=evaluation; content&#95;sha256=c38a2214f1111ab31f6dcfe8d388012267564f83f0e6245f2776fa972dd4e1d8; private evidence<br>前の記録: [行動 81](README.md#record-8228e026dc274728a03a17ea47320669)<br>次の記録: [結果 83](README.md#record-2fe60f07cdb94d8dbb638354c0ceee29) |
| <a id="record-2fe60f07cdb94d8dbb638354c0ceee29"></a>[結果 83](README.md#record-2fe60f07cdb94d8dbb638354c0ceee29)<br>2026-11-14T09:29:26.035368+00:00（記録時刻）<br>[親 &#35;2012](../README.md) / 親の直接活動 | merge&#95;gate.merge&#95;attempt: pr=2014<br>判断: 記録値なし<br>操作: 記録値なし<br>状態: attempting<br>理由: なし（空の一覧）<br>unknown / machine<br>親の確認未記録<br>最終報告の観測対象外（記録された理由による）<br>前回との差: コード: 未確認 / 実行条件: 未確認 / 指示: 未確認 / 要件: 未確認 / 確認済み範囲: 未確認 | 未判断 | 判断待ち | [記録本文](event-2fe60f07cdb94d8dbb638354c0ceee29.json)<br>根拠非公開・記録不足: capture&#95;source=merge&#95;gate.merge; artifact=merge&#95;attempt; content&#95;sha256=f01ac96bcb659cefe16f4864428e8fc9c9a9b1b86a2ed14efc3af17bbb1478b5; private evidence<br>前の記録: [行動 81](README.md#record-8228e026dc274728a03a17ea47320669)、[結果 82](README.md#record-66d13d4ce00e4ccc991c0499700e1b16)<br>次の記録: [結果 84](README.md#record-5c551c2708a2447fbe42a7243faace23) |
| <a id="record-5c551c2708a2447fbe42a7243faace23"></a>[結果 84](README.md#record-5c551c2708a2447fbe42a7243faace23)<br>2026-11-14T09:29:34.592412+00:00（記録時刻）<br>[親 &#35;2012](../README.md) / 親の直接活動 | merge&#95;gate.merge&#95;result: pr=2014<br>判断: 記録値なし<br>操作: 記録値なし<br>状態: merged<br>理由: なし（空の一覧）<br>success / machine<br>親の確認未記録<br>最終報告の観測対象外（記録された理由による）<br>前回との差: コード: 未確認 / 実行条件: 未確認 / 指示: 未確認 / 要件: 未確認 / 確認済み範囲: 未確認 | 未判断 | 判断待ち | [記録本文](event-5c551c2708a2447fbe42a7243faace23.json)<br>根拠非公開・記録不足: capture&#95;source=merge&#95;gate.merge; artifact=merge&#95;result; content&#95;sha256=fe6279667fa49969587fe90fbb1312c7ddc8c407af8e220cf2c4be698b64f71c; private evidence<br>前の記録: [行動 81](README.md#record-8228e026dc274728a03a17ea47320669)、[結果 83](README.md#record-2fe60f07cdb94d8dbb638354c0ceee29) |

<details><summary>反映した記録と補助情報</summary>

- [結果 82](README.md#record-66d13d4ce00e4ccc991c0499700e1b16)<br>時刻: 発生時刻: 未取得: source occurrence time unavailable / 受信時刻: 観測: 2026-11-14T09:25:42.128143+00:00 / 記録時刻: 2026-11-14T09:25:42.128161+00:00<br>補助情報（欠測と累積値を保持、加算なし）: 実効モデル: 未取得: not reported by this source / 実行秒数: 未取得: not reported by this source / 選択モデル: 未取得: not reported by this source / 使用量: 未取得: not reported by this source / 待機秒数: 未取得: not reported by this source
- [結果 83](README.md#record-2fe60f07cdb94d8dbb638354c0ceee29)<br>時刻: 発生時刻: 未取得: source occurrence time unavailable / 受信時刻: 観測: 2026-11-14T09:29:26.035351+00:00 / 記録時刻: 2026-11-14T09:29:26.035368+00:00<br>補助情報（欠測と累積値を保持、加算なし）: 実効モデル: 未取得: not reported by this source / 実行秒数: 未取得: not reported by this source / 選択モデル: 未取得: not reported by this source / 使用量: 未取得: not reported by this source / 待機秒数: 未取得: not reported by this source
- [結果 84](README.md#record-5c551c2708a2447fbe42a7243faace23)<br>時刻: 発生時刻: 未取得: source occurrence time unavailable / 受信時刻: 観測: 2026-11-14T09:29:34.592389+00:00 / 記録時刻: 2026-11-14T09:29:34.592412+00:00<br>補助情報（欠測と累積値を保持、加算なし）: 実効モデル: 未取得: not reported by this source / 実行秒数: 未取得: not reported by this source / 選択モデル: 未取得: not reported by this source / 使用量: 未取得: not reported by this source / 待機秒数: 未取得: not reported by this source

</details>

