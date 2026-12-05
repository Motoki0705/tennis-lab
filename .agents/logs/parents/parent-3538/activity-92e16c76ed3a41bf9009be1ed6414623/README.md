# parent.record-worker-run / 担当issue &#35;3589

結果 → 親の判断と理由 → 実際の行動 → 次の結果を、参照で辿る表示です。

反映範囲: このHEADの記録集合 4 件。記録時刻 2026-12-05T12:13:46.793136+00:00 〜 2026-12-05T12:13:59.892321+00:00。

公開待ち: このHEADのmain反映と、まだGitに無い非公開記録は `decision-log-status` で照合してください。ここでは未公開件数や最新状態を推測しません。

[上の階層](../README.md) · [親一覧](../../README.md)

4 記録 / 判断 0 件。失敗・拒否の結果: 1 件。未判断の結果: 1 件。親の確認未記録: 1 件。判断済み未実行の計画: 0 件。記録不足の最終報告: 0 件（結果イベント単位）。最終報告の観測対象外: 1 件（結果イベント単位）。

直近の観測（受入の判定とは別）: [結果 13447](README.md#record-9df388d690ee472b91f6f391eb9ed6bd) failure / machine: parent.record-worker-run: post-start failure / ValueError / details in private evidence<br>[行動 13448](README.md#record-2c6e7fb431b546ae9da34579b4e53387) 記録 / 終了（成果受入とは別）

## 全記録の詳細

| 時刻・対象 | 結果 | 親の判断と理由 | 次の行動・実行状態 | 根拠 |
| --- | --- | --- | --- | --- |
| <a id="record-09417593de544a659d7bfd38439dfc3d"></a>[行動 13445](README.md#record-09417593de544a659d7bfd38439dfc3d)<br>2026-12-05T12:13:46.793136+00:00（記録時刻）<br>[親 &#35;3538](../README.md) / [担当 &#35;3589](../child-3589/README.md) | 結果記録なし | 記録不足・判断: parent decision not recorded for this operation | parent.record-worker-run: requested<br>記録 / 要求済み・実行未確認 | [記録本文](event-09417593de544a659d7bfd38439dfc3d.json)<br>次の記録: [行動 13446](README.md#record-7eeda8268baf44878860f3ed33b965a4) |
| <a id="record-7eeda8268baf44878860f3ed33b965a4"></a>[行動 13446](README.md#record-7eeda8268baf44878860f3ed33b965a4)<br>2026-12-05T12:13:46.995731+00:00（記録時刻）<br>[親 &#35;3538](../README.md) / [担当 &#35;3589](../child-3589/README.md) | [結果 13447](README.md#record-9df388d690ee472b91f6f391eb9ed6bd) | 記録不足・判断: parent decision not recorded for this operation | parent handler entered; no AI launch implied<br>記録 / 実行中 | [記録本文](event-7eeda8268baf44878860f3ed33b965a4.json)<br>前の記録: [行動 13445](README.md#record-09417593de544a659d7bfd38439dfc3d)<br>次の記録: [結果 13447](README.md#record-9df388d690ee472b91f6f391eb9ed6bd)、[行動 13448](README.md#record-2c6e7fb431b546ae9da34579b4e53387) |
| <a id="record-9df388d690ee472b91f6f391eb9ed6bd"></a>[結果 13447](README.md#record-9df388d690ee472b91f6f391eb9ed6bd)<br>2026-12-05T12:13:59.700777+00:00（記録時刻）<br>[親 &#35;3538](../README.md) / [担当 &#35;3589](../child-3589/README.md) | parent.record-worker-run: post-start failure<br>ValueError<br>details in private evidence<br>failure / machine<br>親の確認未記録<br>最終報告の観測対象外（記録された理由による）<br>前回との差: コード: 未確認 / 実行条件: 未確認 / 指示: 未確認 / 要件: 未確認 / 確認済み範囲: 未確認 | 未判断 | 判断待ち | [記録本文](event-9df388d690ee472b91f6f391eb9ed6bd.json)<br>根拠非公開・記録不足: capture&#95;source=parent.record-worker-run; artifact=command response; content&#95;sha256=d6938941335f4f426796c1dd65083b8e2ebd57317bcc95aeabe3c7888bb6b0af; private evidence<br>前の記録: [行動 13446](README.md#record-7eeda8268baf44878860f3ed33b965a4)<br>次の記録: [行動 13448](README.md#record-2c6e7fb431b546ae9da34579b4e53387) |
| <a id="record-2c6e7fb431b546ae9da34579b4e53387"></a>[行動 13448](README.md#record-2c6e7fb431b546ae9da34579b4e53387)<br>2026-12-05T12:13:59.892321+00:00（記録時刻）<br>[親 &#35;3538](../README.md) / [担当 &#35;3589](../child-3589/README.md) | [結果 13447](README.md#record-9df388d690ee472b91f6f391eb9ed6bd) | 記録不足・判断: parent decision not recorded for this operation | parent.record-worker-run: ended<br>記録 / 終了（成果受入とは別） | [記録本文](event-2c6e7fb431b546ae9da34579b4e53387.json)<br>前の記録: [行動 13446](README.md#record-7eeda8268baf44878860f3ed33b965a4)、[結果 13447](README.md#record-9df388d690ee472b91f6f391eb9ed6bd) |

<details><summary>反映した記録と補助情報</summary>

- [結果 13447](README.md#record-9df388d690ee472b91f6f391eb9ed6bd)<br>時刻: 発生時刻: 未取得: source occurrence time unavailable / 受信時刻: 観測: 2026-12-05T12:13:59.700755+00:00 / 記録時刻: 2026-12-05T12:13:59.700777+00:00<br>補助情報（欠測と累積値を保持、加算なし）: 実効モデル: 未取得: not reported by this source / 実行秒数: 未取得: not reported by this source / 選択モデル: 未取得: not reported by this source / 使用量: 未取得: not reported by this source / 待機秒数: 未取得: not reported by this source

</details>

