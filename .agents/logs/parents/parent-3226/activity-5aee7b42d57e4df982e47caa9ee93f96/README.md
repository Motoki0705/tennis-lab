# parent.run-worker / 担当issue &#35;3303

結果 → 親の判断と理由 → 実際の行動 → 次の結果を、参照で辿る表示です。

反映範囲: このHEADの記録集合 3 件。記録時刻 2026-12-03T11:17:19.850322+00:00 〜 2026-12-03T11:17:20.429733+00:00。

公開待ち: このHEADのmain反映と、まだGitに無い非公開記録は `decision-log-status` で照合してください。ここでは未公開件数や最新状態を推測しません。

[上の階層](../README.md) · [親一覧](../../README.md)

3 記録 / 判断 0 件。失敗・拒否の結果: 1 件。未判断の結果: 1 件。親の確認未記録: 1 件。判断済み未実行の計画: 0 件。記録不足の最終報告: 0 件（結果イベント単位）。最終報告の観測対象外: 1 件（結果イベント単位）。

直近の観測（受入の判定とは別）: [結果 13916](README.md#record-0ad5026cd6f1471c849d234ab632084c) rejected / machine: parent.run-worker: rejected before execution / FileNotFoundError / details in private evidence<br>[行動 13917](README.md#record-c36416d2f5f044cb984ee4aa56c17b61) 新しいAIの起動 / 起動前拒否

## 全記録の詳細

| 時刻・対象 | 結果 | 親の判断と理由 | 次の行動・実行状態 | 根拠 |
| --- | --- | --- | --- | --- |
| <a id="record-8d1fd048d45346788fba859634d9e935"></a>[行動 13915](README.md#record-8d1fd048d45346788fba859634d9e935)<br>2026-12-03T11:17:19.850322+00:00（記録時刻）<br>[親 &#35;3226](../README.md) / [担当 &#35;3303](../child-3303/README.md) | [結果 13916](README.md#record-0ad5026cd6f1471c849d234ab632084c) | 記録不足・判断: parent decision not recorded for this operation | parent.run-worker: requested<br>新しいAIの起動 / 要求済み・実行未確認 | [記録本文](event-8d1fd048d45346788fba859634d9e935.json)<br>次の記録: [結果 13916](README.md#record-0ad5026cd6f1471c849d234ab632084c)、[行動 13917](README.md#record-c36416d2f5f044cb984ee4aa56c17b61) |
| <a id="record-0ad5026cd6f1471c849d234ab632084c"></a>[結果 13916](README.md#record-0ad5026cd6f1471c849d234ab632084c)<br>2026-12-03T11:17:20.124045+00:00（記録時刻）<br>[親 &#35;3226](../README.md) / [担当 &#35;3303](../child-3303/README.md) | parent.run-worker: rejected before execution<br>FileNotFoundError<br>details in private evidence<br>rejected / machine<br>親の確認未記録<br>最終報告の観測対象外（記録された理由による）<br>前回との差: コード: 未確認 / 実行条件: 未確認 / 指示: 未確認 / 要件: 未確認 / 確認済み範囲: 未確認 | 未判断 | 判断待ち | [記録本文](event-0ad5026cd6f1471c849d234ab632084c.json)<br>根拠非公開・記録不足: capture&#95;source=parent.run-worker; artifact=command response; content&#95;sha256=ec58d1983b90766b8eca541f47a9f20fcbc4d67916f4b2896ec1914e3d26e57b; private evidence<br>前の記録: [行動 13915](README.md#record-8d1fd048d45346788fba859634d9e935)<br>次の記録: [行動 13917](README.md#record-c36416d2f5f044cb984ee4aa56c17b61) |
| <a id="record-c36416d2f5f044cb984ee4aa56c17b61"></a>[行動 13917](README.md#record-c36416d2f5f044cb984ee4aa56c17b61)<br>2026-12-03T11:17:20.429733+00:00（記録時刻）<br>[親 &#35;3226](../README.md) / [担当 &#35;3303](../child-3303/README.md) | [結果 13916](README.md#record-0ad5026cd6f1471c849d234ab632084c) | 記録不足・判断: parent decision not recorded for this operation | parent.run-worker: rejected&#95;before&#95;start<br>新しいAIの起動 / 起動前拒否 | [記録本文](event-c36416d2f5f044cb984ee4aa56c17b61.json)<br>前の記録: [行動 13915](README.md#record-8d1fd048d45346788fba859634d9e935)、[結果 13916](README.md#record-0ad5026cd6f1471c849d234ab632084c) |

<details><summary>反映した記録と補助情報</summary>

- [結果 13916](README.md#record-0ad5026cd6f1471c849d234ab632084c)<br>時刻: 発生時刻: 未取得: source occurrence time unavailable / 受信時刻: 観測: 2026-12-03T11:17:20.124030+00:00 / 記録時刻: 2026-12-03T11:17:20.124045+00:00<br>補助情報（欠測と累積値を保持、加算なし）: 実効モデル: 未取得: not reported by this source / 実行秒数: 未取得: not reported by this source / 選択モデル: 未取得: not reported by this source / 使用量: 未取得: not reported by this source / 待機秒数: 未取得: not reported by this source

</details>

