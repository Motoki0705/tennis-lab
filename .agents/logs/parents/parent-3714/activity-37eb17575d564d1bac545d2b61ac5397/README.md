# worker&#95;logs.receive / 担当issue &#35;3752

結果 → 親の判断と理由 → 実際の行動 → 次の結果を、参照で辿る表示です。

反映範囲: このHEADの記録集合 3 件。記録時刻 2026-12-07T13:52:38.916828+00:00 〜 2026-12-07T13:52:39.197619+00:00。

公開待ち: このHEADのmain反映と、まだGitに無い非公開記録は `decision-log-status` で照合してください。ここでは未公開件数や最新状態を推測しません。

[上の階層](../README.md) · [親一覧](../../README.md)

3 記録 / 判断 0 件。失敗・拒否の結果: 0 件。未判断の結果: 1 件。親の確認未記録: 1 件。判断済み未実行の計画: 0 件。記録不足の最終報告: 0 件（結果イベント単位）。最終報告の観測対象外: 0 件（結果イベント単位）。

公開workerログ: 1 ターン（分母）。対応イベントあり: 1 ターン / 対応イベントなし: 0 ターン。イベントのみ: 0 ターン。和集合: 1 ターン。最終報告なし（終了・欠落の根拠あり）: 0 ターン。稼働中: 0 ターン。終了未確認: 0 ターン。最終報告あり・公開保留: 0 ターン。

対応数は公開worker3ファイルのあるターンを分母にしたものです。イベントのみのターンを加えた和集合とは分けます。対応イベントの存在は、親判断の記録・受入・網羅性を保証しません。

直近の観測（受入の判定とは別）: [結果 327](README.md#record-d6bac58ebc4e48edbb499615349f5453) partial / machine: worker&#95;logs.receive: delegation&#95;key=d-114d6f64f33f4da982a9900844364de2 / ターン: 3 / 状態: ready<br>[行動 328](README.md#record-ba75e497d71d4febba238d0900ce44cc) 記録 / 終了（成果受入とは別）

## 全記録の詳細

| 時刻・対象 | 結果 | 親の判断と理由 | 次の行動・実行状態 | 根拠 |
| --- | --- | --- | --- | --- |
| <a id="record-25b66a0b93e84aef97eccac05e5f68fe"></a>[行動 326](README.md#record-25b66a0b93e84aef97eccac05e5f68fe)<br>2026-12-07T13:52:38.916828+00:00（記録時刻）<br>[親 &#35;3714](../README.md) / [担当 &#35;3752](../child-3752/README.md) / [ターン 3](../child-3752/d-114d6f64f33f4da982a9900844364de2/turn-0003/README.md) | [結果 327](README.md#record-d6bac58ebc4e48edbb499615349f5453) | 記録不足・判断: parent decision not recorded for this operation | worker&#95;logs.receive: requested<br>記録 / 要求済み・実行未確認 | [記録本文](event-25b66a0b93e84aef97eccac05e5f68fe.json)<br>次の記録: [結果 327](README.md#record-d6bac58ebc4e48edbb499615349f5453)、[行動 328](README.md#record-ba75e497d71d4febba238d0900ce44cc) |
| <a id="record-d6bac58ebc4e48edbb499615349f5453"></a>[結果 327](README.md#record-d6bac58ebc4e48edbb499615349f5453)<br>2026-12-07T13:52:39.066760+00:00（記録時刻）<br>[親 &#35;3714](../README.md) / [担当 &#35;3752](../child-3752/README.md) / [ターン 3](../child-3752/d-114d6f64f33f4da982a9900844364de2/turn-0003/README.md) | worker&#95;logs.receive: delegation&#95;key=d-114d6f64f33f4da982a9900844364de2<br>ターン: 3<br>状態: ready<br>段階: receipt&#95;verified<br>main保存確認: いいえ<br>エラー: 記録値なし<br>partial / machine<br>親の確認未記録<br>最終報告あり: 根拠非公開・記録不足: capture&#95;source=worker&#95;logs.receive; artifact=fixed final receipt; content&#95;sha256=fd9aa44cf7d02e07e622c2c3e69e1e422f6c04da3d1258af44d0535e5df5f422; private evidence<br>終了確認 / 最終報告あり / 公開保留（観測時点）<br>前回との差: コード: 未確認 / 実行条件: 未確認 / 指示: 未確認 / 要件: 未確認 / 確認済み範囲: 未確認 | 未判断 | 判断待ち | [記録本文](event-d6bac58ebc4e48edbb499615349f5453.json)<br>根拠非公開・記録不足: capture&#95;source=worker&#95;logs.receive; artifact=worker-log journal publication view; content&#95;sha256=500745367c6e6f2b666c8a92c697ae296d2a060cc7d63f82c5d30ac0e31f976b; private evidence<br>前の記録: [行動 326](README.md#record-25b66a0b93e84aef97eccac05e5f68fe)<br>次の記録: [行動 328](README.md#record-ba75e497d71d4febba238d0900ce44cc)、[結果 349](../activity-a354f87699c24db8a46bd1b8c230140e/README.md#record-0480ccc178164ad7835c977666d22672) |
| <a id="record-ba75e497d71d4febba238d0900ce44cc"></a>[行動 328](README.md#record-ba75e497d71d4febba238d0900ce44cc)<br>2026-12-07T13:52:39.197619+00:00（記録時刻）<br>[親 &#35;3714](../README.md) / [担当 &#35;3752](../child-3752/README.md) / [ターン 3](../child-3752/d-114d6f64f33f4da982a9900844364de2/turn-0003/README.md) | [結果 327](README.md#record-d6bac58ebc4e48edbb499615349f5453) | 記録不足・判断: parent decision not recorded for this operation | worker&#95;logs.receive: ended<br>記録 / 終了（成果受入とは別） | [記録本文](event-ba75e497d71d4febba238d0900ce44cc.json)<br>前の記録: [行動 326](README.md#record-25b66a0b93e84aef97eccac05e5f68fe)、[結果 327](README.md#record-d6bac58ebc4e48edbb499615349f5453) |

<details><summary>反映した記録と補助情報</summary>

- [結果 327](README.md#record-d6bac58ebc4e48edbb499615349f5453)<br>時刻: 発生時刻: 未取得: source occurrence time unavailable / 受信時刻: 観測: 2026-12-07T13:52:39.066745+00:00 / 記録時刻: 2026-12-07T13:52:39.066760+00:00<br>補助情報（欠測と累積値を保持、加算なし）: 実効モデル: 未取得: not reported by this source / 実行秒数: 未取得: not reported by this source / 選択モデル: 未取得: not reported by this source / 使用量: 未取得: not reported by this source / 待機秒数: 未取得: not reported by this source

</details>

