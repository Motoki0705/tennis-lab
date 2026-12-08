# parent.run-worker / 担当issue &#35;2446

結果 → 親の判断と理由 → 実際の行動 → 次の結果を、参照で辿る表示です。

反映範囲: このHEADの記録集合 3 件。記録時刻 2026-11-24T05:35:20.804801+00:00 〜 2026-11-24T05:35:21.241056+00:00。

公開待ち: このHEADのmain反映と、まだGitに無い非公開記録は `decision-log-status` で照合してください。ここでは未公開件数や最新状態を推測しません。

[上の階層](../README.md) · [親一覧](../../README.md)

3 記録 / 判断 0 件。失敗・拒否の結果: 1 件。未判断の結果: 1 件。親の確認未記録: 1 件。判断済み未実行の計画: 0 件。記録不足の最終報告: 0 件（結果イベント単位）。最終報告の観測対象外: 1 件（結果イベント単位）。

公開workerログ: 1 ターン（分母）。対応イベントあり: 1 ターン / 対応イベントなし: 0 ターン。イベントのみ: 0 ターン。和集合: 1 ターン。最終報告なし（終了・欠落の根拠あり）: 0 ターン。稼働中: 0 ターン。終了未確認: 0 ターン。最終報告あり・公開保留: 0 ターン。

対応数は公開worker3ファイルのあるターンを分母にしたものです。イベントのみのターンを加えた和集合とは分けます。対応イベントの存在は、親判断の記録・受入・網羅性を保証しません。

直近の観測（受入の判定とは別）: [結果 431](README.md#record-dd95082733a04f859eaf6630ac3e0be9) rejected / machine: parent.run-worker: rejected before execution / ValueError / details in private evidence<br>[行動 432](README.md#record-d2f9ff5528384849847ea1ed5501b973) 同じAIの継続 / 起動前拒否

## 全記録の詳細

| 時刻・対象 | 結果 | 親の判断と理由 | 次の行動・実行状態 | 根拠 |
| --- | --- | --- | --- | --- |
| <a id="record-71ff655d5e144175a18deb73469831ac"></a>[行動 430](README.md#record-71ff655d5e144175a18deb73469831ac)<br>2026-11-24T05:35:20.804801+00:00（記録時刻）<br>[親 &#35;1739](../README.md) / [担当 &#35;2446](../child-2446/README.md) / [ターン 2](../child-2446/d-239b89ed8b2b4b049484abc73dbc1bf3/turn-0002/README.md) | [結果 431](README.md#record-dd95082733a04f859eaf6630ac3e0be9) | 記録不足・判断: parent decision not recorded for this operation | parent.run-worker: requested<br>同じAIの継続 / 要求済み・実行未確認 | [記録本文](event-71ff655d5e144175a18deb73469831ac.json)<br>次の記録: [結果 431](README.md#record-dd95082733a04f859eaf6630ac3e0be9)、[行動 432](README.md#record-d2f9ff5528384849847ea1ed5501b973) |
| <a id="record-dd95082733a04f859eaf6630ac3e0be9"></a>[結果 431](README.md#record-dd95082733a04f859eaf6630ac3e0be9)<br>2026-11-24T05:35:21.044902+00:00（記録時刻）<br>[親 &#35;1739](../README.md) / [担当 &#35;2446](../child-2446/README.md) / [ターン 2](../child-2446/d-239b89ed8b2b4b049484abc73dbc1bf3/turn-0002/README.md) | parent.run-worker: rejected before execution<br>ValueError<br>details in private evidence<br>rejected / machine<br>親の確認未記録<br>最終報告の観測対象外（記録された理由による）<br>前回との差: コード: 未確認 / 実行条件: 未確認 / 指示: 未確認 / 要件: 未確認 / 確認済み範囲: 未確認 | 未判断 | 判断待ち | [記録本文](event-dd95082733a04f859eaf6630ac3e0be9.json)<br>根拠非公開・記録不足: capture&#95;source=parent.run-worker; artifact=command response; content&#95;sha256=b31e0280d36d10ff346e6a1cfcee40eaa1539ad605b3eee242e528a06444e22e; private evidence<br>前の記録: [行動 430](README.md#record-71ff655d5e144175a18deb73469831ac)、[結果 394](../activity-f73af834d1764c00b94e871da8332725/README.md#record-5edc3e9b5af64d83b772d93b67a4f375)<br>次の記録: [行動 432](README.md#record-d2f9ff5528384849847ea1ed5501b973) |
| <a id="record-d2f9ff5528384849847ea1ed5501b973"></a>[行動 432](README.md#record-d2f9ff5528384849847ea1ed5501b973)<br>2026-11-24T05:35:21.241056+00:00（記録時刻）<br>[親 &#35;1739](../README.md) / [担当 &#35;2446](../child-2446/README.md) / [ターン 2](../child-2446/d-239b89ed8b2b4b049484abc73dbc1bf3/turn-0002/README.md) | [結果 431](README.md#record-dd95082733a04f859eaf6630ac3e0be9) | 記録不足・判断: parent decision not recorded for this operation | parent.run-worker: rejected&#95;before&#95;start<br>同じAIの継続 / 起動前拒否 | [記録本文](event-d2f9ff5528384849847ea1ed5501b973.json)<br>前の記録: [行動 430](README.md#record-71ff655d5e144175a18deb73469831ac)、[結果 431](README.md#record-dd95082733a04f859eaf6630ac3e0be9) |

<details><summary>反映した記録と補助情報</summary>

- [結果 431](README.md#record-dd95082733a04f859eaf6630ac3e0be9)<br>時刻: 発生時刻: 未取得: source occurrence time unavailable / 受信時刻: 観測: 2026-11-24T05:35:21.044879+00:00 / 記録時刻: 2026-11-24T05:35:21.044902+00:00<br>補助情報（欠測と累積値を保持、加算なし）: 実効モデル: 未取得: not reported by this source / 実行秒数: 未取得: not reported by this source / 選択モデル: 未取得: not reported by this source / 使用量: 未取得: not reported by this source / 待機秒数: 未取得: not reported by this source

</details>

