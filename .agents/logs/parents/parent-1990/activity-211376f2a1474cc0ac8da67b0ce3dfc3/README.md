# parent.record-result / 担当issue &#35;1990

結果 → 親の判断と理由 → 実際の行動 → 次の結果を、参照で辿る表示です。

反映範囲: このHEADの記録集合 4 件。記録時刻 2026-11-15T14:17:01.271792+00:00 〜 2026-11-15T14:17:11.202211+00:00。

公開待ち: このHEADのmain反映と、まだGitに無い非公開記録は `decision-log-status` で照合してください。ここでは未公開件数や最新状態を推測しません。

[上の階層](../README.md) · [親一覧](../../README.md)

4 記録 / 判断 0 件。失敗・拒否の結果: 1 件。未判断の結果: 1 件。親の確認未記録: 1 件。判断済み未実行の計画: 0 件。記録不足の最終報告: 0 件（結果イベント単位）。最終報告の観測対象外: 1 件（結果イベント単位）。

公開workerログ: 1 ターン（分母）。対応イベントあり: 1 ターン / 対応イベントなし: 0 ターン。イベントのみ: 0 ターン。和集合: 1 ターン。最終報告なし（終了・欠落の根拠あり）: 0 ターン。稼働中: 0 ターン。終了未確認: 0 ターン。最終報告あり・公開保留: 0 ターン。

対応数は公開worker3ファイルのあるターンを分母にしたものです。イベントのみのターンを加えた和集合とは分けます。対応イベントの存在は、親判断の記録・受入・網羅性を保証しません。

直近の観測（受入の判定とは別）: [結果 873](README.md#record-ad07d2ca2ef24da3b3a9634b695f64b0) failure / machine: parent.record-result: post-start failure / ValueError / details in private evidence<br>[行動 874](README.md#record-9929704044f642c19d00f3f8f023ae41) 検証 / 終了（成果受入とは別）

## 全記録の詳細

| 時刻・対象 | 結果 | 親の判断と理由 | 次の行動・実行状態 | 根拠 |
| --- | --- | --- | --- | --- |
| <a id="record-a57f3dd573074bc6bf5bcea48181edfa"></a>[行動 871](README.md#record-a57f3dd573074bc6bf5bcea48181edfa)<br>2026-11-15T14:17:01.271792+00:00（記録時刻）<br>[親 &#35;1990](../README.md) / [担当 &#35;1990](../child-1990/README.md) / [ターン 17](../child-1990/d-58cf1b466ebf4320b9a56b4ef73b1161/turn-0017/README.md) | 結果記録なし | 記録不足・判断: parent decision not recorded for this operation | parent.record-result: requested<br>検証 / 要求済み・実行未確認 | [記録本文](event-a57f3dd573074bc6bf5bcea48181edfa.json)<br>次の記録: [行動 872](README.md#record-a62017f8fcdc4b20b7a0731b20bbe757) |
| <a id="record-a62017f8fcdc4b20b7a0731b20bbe757"></a>[行動 872](README.md#record-a62017f8fcdc4b20b7a0731b20bbe757)<br>2026-11-15T14:17:01.687333+00:00（記録時刻）<br>[親 &#35;1990](../README.md) / [担当 &#35;1990](../child-1990/README.md) / [ターン 17](../child-1990/d-58cf1b466ebf4320b9a56b4ef73b1161/turn-0017/README.md) | [結果 873](README.md#record-ad07d2ca2ef24da3b3a9634b695f64b0) | 記録不足・判断: parent decision not recorded for this operation | parent handler entered; no AI launch implied<br>検証 / 実行中 | [記録本文](event-a62017f8fcdc4b20b7a0731b20bbe757.json)<br>前の記録: [行動 871](README.md#record-a57f3dd573074bc6bf5bcea48181edfa)<br>次の記録: [結果 873](README.md#record-ad07d2ca2ef24da3b3a9634b695f64b0)、[行動 874](README.md#record-9929704044f642c19d00f3f8f023ae41) |
| <a id="record-ad07d2ca2ef24da3b3a9634b695f64b0"></a>[結果 873](README.md#record-ad07d2ca2ef24da3b3a9634b695f64b0)<br>2026-11-15T14:17:10.651868+00:00（記録時刻）<br>[親 &#35;1990](../README.md) / [担当 &#35;1990](../child-1990/README.md) / [ターン 17](../child-1990/d-58cf1b466ebf4320b9a56b4ef73b1161/turn-0017/README.md) | parent.record-result: post-start failure<br>ValueError<br>details in private evidence<br>failure / machine<br>親の確認未記録<br>最終報告の観測対象外（記録された理由による）<br>前回との差: コード: 未確認 / 実行条件: 未確認 / 指示: 未確認 / 要件: 未確認 / 確認済み範囲: 未確認 | 未判断 | 判断待ち | [記録本文](event-ad07d2ca2ef24da3b3a9634b695f64b0.json)<br>根拠非公開・記録不足: capture&#95;source=parent.record-result; artifact=command response; content&#95;sha256=660b5a6a41a057c3ce1116de7109df5eff62f6be095c97130796e7076412cc91; private evidence<br>前の記録: [行動 872](README.md#record-a62017f8fcdc4b20b7a0731b20bbe757)<br>次の記録: [行動 874](README.md#record-9929704044f642c19d00f3f8f023ae41) |
| <a id="record-9929704044f642c19d00f3f8f023ae41"></a>[行動 874](README.md#record-9929704044f642c19d00f3f8f023ae41)<br>2026-11-15T14:17:11.202211+00:00（記録時刻）<br>[親 &#35;1990](../README.md) / [担当 &#35;1990](../child-1990/README.md) / [ターン 17](../child-1990/d-58cf1b466ebf4320b9a56b4ef73b1161/turn-0017/README.md) | [結果 873](README.md#record-ad07d2ca2ef24da3b3a9634b695f64b0) | 記録不足・判断: parent decision not recorded for this operation | parent.record-result: ended<br>検証 / 終了（成果受入とは別） | [記録本文](event-9929704044f642c19d00f3f8f023ae41.json)<br>前の記録: [行動 872](README.md#record-a62017f8fcdc4b20b7a0731b20bbe757)、[結果 873](README.md#record-ad07d2ca2ef24da3b3a9634b695f64b0) |

<details><summary>反映した記録と補助情報</summary>

- [結果 873](README.md#record-ad07d2ca2ef24da3b3a9634b695f64b0)<br>時刻: 発生時刻: 未取得: source occurrence time unavailable / 受信時刻: 観測: 2026-11-15T14:17:10.651851+00:00 / 記録時刻: 2026-11-15T14:17:10.651868+00:00<br>補助情報（欠測と累積値を保持、加算なし）: 実効モデル: 未取得: not reported by this source / 実行秒数: 未取得: not reported by this source / 選択モデル: 未取得: not reported by this source / 使用量: 未取得: not reported by this source / 待機秒数: 未取得: not reported by this source

</details>

