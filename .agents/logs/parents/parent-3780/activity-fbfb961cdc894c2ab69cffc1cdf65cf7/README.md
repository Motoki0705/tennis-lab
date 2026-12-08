# worker&#95;logs.reject-unstarted / 担当issue &#35;3784

結果 → 親の判断と理由 → 実際の行動 → 次の結果を、参照で辿る表示です。

反映範囲: このHEADの記録集合 3 件。記録時刻 2026-12-08T01:58:39.711980+00:00 〜 2026-12-08T01:58:41.320148+00:00。

公開待ち: このHEADのmain反映と、まだGitに無い非公開記録は `decision-log-status` で照合してください。ここでは未公開件数や最新状態を推測しません。

[上の階層](../README.md) · [親一覧](../../README.md)

3 記録 / 判断 0 件。失敗・拒否の結果: 1 件。未判断の結果: 1 件。親の確認未記録: 1 件。判断済み未実行の計画: 0 件。記録不足の最終報告: 0 件（結果イベント単位）。最終報告の観測対象外: 1 件（結果イベント単位）。

公開workerログ: 0 ターン（分母）。対応イベントあり: 0 ターン / 対応イベントなし: 0 ターン。イベントのみ: 1 ターン。和集合: 1 ターン。最終報告なし（終了・欠落の根拠あり）: 0 ターン。稼働中: 0 ターン。終了未確認: 0 ターン。最終報告あり・公開保留: 0 ターン。

対応数は公開worker3ファイルのあるターンを分母にしたものです。イベントのみのターンを加えた和集合とは分けます。対応イベントの存在は、親判断の記録・受入・網羅性を保証しません。

直近の観測（受入の判定とは別）: [結果 354](README.md#record-5a0d1b3000fa489badc45f28602abcdf) failure / machine: worker&#95;logs.reject-unstarted: delegation&#95;key=d-f240d26ba81b4afeb18e310028f30604 / ターン: 14 / 状態: worker&#95;failed<br>[行動 355](README.md#record-051994f7ee5c43339ce0674c0515159c) 記録 / 終了（成果受入とは別）

## 全記録の詳細

| 時刻・対象 | 結果 | 親の判断と理由 | 次の行動・実行状態 | 根拠 |
| --- | --- | --- | --- | --- |
| <a id="record-f424f113eae74b67928f48a66f9a66e4"></a>[行動 353](README.md#record-f424f113eae74b67928f48a66f9a66e4)<br>2026-12-08T01:58:39.711980+00:00（記録時刻）<br>[親 &#35;3780](../README.md) / [担当 &#35;3784](../child-3784/README.md) / [ターン 14](../child-3784/d-f240d26ba81b4afeb18e310028f30604/turn-0014/README.md) | [結果 354](README.md#record-5a0d1b3000fa489badc45f28602abcdf) | 記録不足・判断: parent decision not recorded for this operation | worker&#95;logs.reject-unstarted: requested<br>記録 / 要求済み・実行未確認 | [記録本文](event-f424f113eae74b67928f48a66f9a66e4.json)<br>次の記録: [結果 354](README.md#record-5a0d1b3000fa489badc45f28602abcdf)、[行動 355](README.md#record-051994f7ee5c43339ce0674c0515159c) |
| <a id="record-5a0d1b3000fa489badc45f28602abcdf"></a>[結果 354](README.md#record-5a0d1b3000fa489badc45f28602abcdf)<br>2026-12-08T01:58:40.573072+00:00（記録時刻）<br>[親 &#35;3780](../README.md) / [担当 &#35;3784](../child-3784/README.md) / [ターン 14](../child-3784/d-f240d26ba81b4afeb18e310028f30604/turn-0014/README.md) | worker&#95;logs.reject-unstarted: delegation&#95;key=d-f240d26ba81b4afeb18e310028f30604<br>ターン: 14<br>状態: worker&#95;failed<br>段階: not&#95;started<br>main保存確認: いいえ<br>エラー: runner&#95;not&#95;started<br>failure / machine<br>親の確認未記録<br>最終報告の観測対象外（記録された理由による）<br>起動前拒否 / 最終報告の有無は未確認 / 公開保留（観測時点）<br>前回との差: コード: 未確認 / 実行条件: 未確認 / 指示: 未確認 / 要件: 未確認 / 確認済み範囲: 未確認 | 未判断 | 判断待ち | [記録本文](event-5a0d1b3000fa489badc45f28602abcdf.json)<br>根拠非公開・記録不足: capture&#95;source=worker&#95;logs.reject-unstarted; artifact=worker-log journal publication view; content&#95;sha256=4f453728ac9f0987b3e63728eb7e91924c4cb7c48718cfc4e60aec4e18720c0d; private evidence<br>前の記録: [行動 353](README.md#record-f424f113eae74b67928f48a66f9a66e4)<br>次の記録: [行動 355](README.md#record-051994f7ee5c43339ce0674c0515159c) |
| <a id="record-051994f7ee5c43339ce0674c0515159c"></a>[行動 355](README.md#record-051994f7ee5c43339ce0674c0515159c)<br>2026-12-08T01:58:41.320148+00:00（記録時刻）<br>[親 &#35;3780](../README.md) / [担当 &#35;3784](../child-3784/README.md) / [ターン 14](../child-3784/d-f240d26ba81b4afeb18e310028f30604/turn-0014/README.md) | [結果 354](README.md#record-5a0d1b3000fa489badc45f28602abcdf) | 記録不足・判断: parent decision not recorded for this operation | worker&#95;logs.reject-unstarted: ended<br>記録 / 終了（成果受入とは別） | [記録本文](event-051994f7ee5c43339ce0674c0515159c.json)<br>前の記録: [行動 353](README.md#record-f424f113eae74b67928f48a66f9a66e4)、[結果 354](README.md#record-5a0d1b3000fa489badc45f28602abcdf) |

<details><summary>反映した記録と補助情報</summary>

- [結果 354](README.md#record-5a0d1b3000fa489badc45f28602abcdf)<br>時刻: 発生時刻: 未取得: source occurrence time unavailable / 受信時刻: 観測: 2026-12-08T01:58:40.573057+00:00 / 記録時刻: 2026-12-08T01:58:40.573072+00:00<br>補助情報（欠測と累積値を保持、加算なし）: 実効モデル: 未取得: not reported by this source / 実行秒数: 未取得: not reported by this source / 選択モデル: 未取得: not reported by this source / 使用量: 未取得: not reported by this source / 待機秒数: 未取得: not reported by this source

</details>

