# worker&#95;logs.receive / 担当issue &#35;3722

結果 → 親の判断と理由 → 実際の行動 → 次の結果を、参照で辿る表示です。

反映範囲: このHEADの記録集合 3 件。記録時刻 2026-12-07T11:42:38.304243+00:00 〜 2026-12-07T11:42:38.674007+00:00。

公開待ち: このHEADのmain反映と、まだGitに無い非公開記録は `decision-log-status` で照合してください。ここでは未公開件数や最新状態を推測しません。

[上の階層](../README.md) · [親一覧](../../README.md)

3 記録 / 判断 0 件。失敗・拒否の結果: 0 件。未判断の結果: 1 件。親の確認未記録: 1 件。判断済み未実行の計画: 0 件。記録不足の最終報告: 0 件（結果イベント単位）。最終報告の観測対象外: 0 件（結果イベント単位）。

公開workerログ: 1 ターン（分母）。対応イベントあり: 1 ターン / 対応イベントなし: 0 ターン。イベントのみ: 0 ターン。和集合: 1 ターン。最終報告なし（終了・欠落の根拠あり）: 0 ターン。稼働中: 0 ターン。終了未確認: 0 ターン。最終報告あり・公開保留: 0 ターン。

対応数は公開worker3ファイルのあるターンを分母にしたものです。イベントのみのターンを加えた和集合とは分けます。対応イベントの存在は、親判断の記録・受入・網羅性を保証しません。

直近の観測（受入の判定とは別）: [結果 375](README.md#record-dad0d159f4934cfb9bffe02477a6f946) partial / machine: worker&#95;logs.receive: delegation&#95;key=d-7a3e96d90b904ece948206486ba53fdb / ターン: 7 / 状態: ready<br>[行動 376](README.md#record-be59f575bc8a4e86a956ecc6f6a90dd6) 記録 / 終了（成果受入とは別）

## 全記録の詳細

| 時刻・対象 | 結果 | 親の判断と理由 | 次の行動・実行状態 | 根拠 |
| --- | --- | --- | --- | --- |
| <a id="record-648faf27ac6c4851917b910775f0f4c3"></a>[行動 374](README.md#record-648faf27ac6c4851917b910775f0f4c3)<br>2026-12-07T11:42:38.304243+00:00（記録時刻）<br>[親 &#35;3700](../README.md) / [担当 &#35;3722](../child-3722/README.md) / [ターン 7](../child-3722/d-7a3e96d90b904ece948206486ba53fdb/turn-0007/README.md) | [結果 375](README.md#record-dad0d159f4934cfb9bffe02477a6f946) | 記録不足・判断: parent decision not recorded for this operation | worker&#95;logs.receive: requested<br>記録 / 要求済み・実行未確認 | [記録本文](event-648faf27ac6c4851917b910775f0f4c3.json)<br>次の記録: [結果 375](README.md#record-dad0d159f4934cfb9bffe02477a6f946)、[行動 376](README.md#record-be59f575bc8a4e86a956ecc6f6a90dd6) |
| <a id="record-dad0d159f4934cfb9bffe02477a6f946"></a>[結果 375](README.md#record-dad0d159f4934cfb9bffe02477a6f946)<br>2026-12-07T11:42:38.489271+00:00（記録時刻）<br>[親 &#35;3700](../README.md) / [担当 &#35;3722](../child-3722/README.md) / [ターン 7](../child-3722/d-7a3e96d90b904ece948206486ba53fdb/turn-0007/README.md) | worker&#95;logs.receive: delegation&#95;key=d-7a3e96d90b904ece948206486ba53fdb<br>ターン: 7<br>状態: ready<br>段階: receipt&#95;verified<br>main保存確認: いいえ<br>エラー: 記録値なし<br>partial / machine<br>親の確認未記録<br>最終報告あり: 根拠非公開・記録不足: capture&#95;source=worker&#95;logs.receive; artifact=fixed final receipt; content&#95;sha256=78845d0332d93c8d01ebec337628373a0de4bab03d64decd58b4da40f0a33051; private evidence<br>終了確認 / 最終報告あり / 公開保留（観測時点）<br>前回との差: コード: 未確認 / 実行条件: 未確認 / 指示: 未確認 / 要件: 未確認 / 確認済み範囲: 未確認 | 未判断 | 判断待ち | [記録本文](event-dad0d159f4934cfb9bffe02477a6f946.json)<br>根拠非公開・記録不足: capture&#95;source=worker&#95;logs.receive; artifact=worker-log journal publication view; content&#95;sha256=af0f6b4cf79772b29e8ecd6ff6eca83b9fd89651c32d1c9c85bc6c8a3e22b205; private evidence<br>前の記録: [行動 374](README.md#record-648faf27ac6c4851917b910775f0f4c3)<br>次の記録: [行動 376](README.md#record-be59f575bc8a4e86a956ecc6f6a90dd6)、[結果 391](../activity-fd02e27758bf4d1d92794fe17da530e6/README.md#record-f81f42856f5c4effa9573dfb7c407f8c) |
| <a id="record-be59f575bc8a4e86a956ecc6f6a90dd6"></a>[行動 376](README.md#record-be59f575bc8a4e86a956ecc6f6a90dd6)<br>2026-12-07T11:42:38.674007+00:00（記録時刻）<br>[親 &#35;3700](../README.md) / [担当 &#35;3722](../child-3722/README.md) / [ターン 7](../child-3722/d-7a3e96d90b904ece948206486ba53fdb/turn-0007/README.md) | [結果 375](README.md#record-dad0d159f4934cfb9bffe02477a6f946) | 記録不足・判断: parent decision not recorded for this operation | worker&#95;logs.receive: ended<br>記録 / 終了（成果受入とは別） | [記録本文](event-be59f575bc8a4e86a956ecc6f6a90dd6.json)<br>前の記録: [行動 374](README.md#record-648faf27ac6c4851917b910775f0f4c3)、[結果 375](README.md#record-dad0d159f4934cfb9bffe02477a6f946) |

<details><summary>反映した記録と補助情報</summary>

- [結果 375](README.md#record-dad0d159f4934cfb9bffe02477a6f946)<br>時刻: 発生時刻: 未取得: source occurrence time unavailable / 受信時刻: 観測: 2026-12-07T11:42:38.489255+00:00 / 記録時刻: 2026-12-07T11:42:38.489271+00:00<br>補助情報（欠測と累積値を保持、加算なし）: 実効モデル: 未取得: not reported by this source / 実行秒数: 未取得: not reported by this source / 選択モデル: 未取得: not reported by this source / 使用量: 未取得: not reported by this source / 待機秒数: 未取得: not reported by this source

</details>

