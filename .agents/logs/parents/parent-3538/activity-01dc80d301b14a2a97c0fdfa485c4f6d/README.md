# worker&#95;logs.reject-unstarted / 担当issue &#35;3610

結果 → 親の判断と理由 → 実際の行動 → 次の結果を、参照で辿る表示です。

反映範囲: このHEADの記録集合 3 件。記録時刻 2026-12-05T12:55:55.343017+00:00 〜 2026-12-05T12:55:55.929664+00:00。

公開待ち: このHEADのmain反映と、まだGitに無い非公開記録は `decision-log-status` で照合してください。ここでは未公開件数や最新状態を推測しません。

[上の階層](../README.md) · [親一覧](../../README.md)

3 記録 / 判断 0 件。失敗・拒否の結果: 1 件。未判断の結果: 1 件。親の確認未記録: 1 件。判断済み未実行の計画: 0 件。記録不足の最終報告: 0 件（結果イベント単位）。最終報告の観測対象外: 1 件（結果イベント単位）。

公開workerログ: 0 ターン（分母）。対応イベントあり: 0 ターン / 対応イベントなし: 0 ターン。イベントのみ: 1 ターン。和集合: 1 ターン。最終報告なし（終了・欠落の根拠あり）: 0 ターン。稼働中: 0 ターン。終了未確認: 0 ターン。最終報告あり・公開保留: 0 ターン。

対応数は公開worker3ファイルのあるターンを分母にしたものです。イベントのみのターンを加えた和集合とは分けます。対応イベントの存在は、親判断の記録・受入・網羅性を保証しません。

直近の観測（受入の判定とは別）: [結果 13556](README.md#record-a8d33ad267a142ca8d5680fe451f7325) failure / machine: worker&#95;logs.reject-unstarted: delegation&#95;key=d-87f2cbb4b3c24e079386e20d7d973373 / ターン: 1 / 状態: worker&#95;failed<br>[行動 13557](README.md#record-34f8cd4d49aa467293ba0506f25f9d26) 記録 / 終了（成果受入とは別）

## 全記録の詳細

| 時刻・対象 | 結果 | 親の判断と理由 | 次の行動・実行状態 | 根拠 |
| --- | --- | --- | --- | --- |
| <a id="record-73e86072ddc5455f9fdf63f4c53d38c9"></a>[行動 13555](README.md#record-73e86072ddc5455f9fdf63f4c53d38c9)<br>2026-12-05T12:55:55.343017+00:00（記録時刻）<br>[親 &#35;3538](../README.md) / [担当 &#35;3610](../child-3610/README.md) / [ターン 1](../child-3610/d-87f2cbb4b3c24e079386e20d7d973373/turn-0001/README.md) | [結果 13556](README.md#record-a8d33ad267a142ca8d5680fe451f7325) | 記録不足・判断: parent decision not recorded for this operation | worker&#95;logs.reject-unstarted: requested<br>記録 / 要求済み・実行未確認 | [記録本文](event-73e86072ddc5455f9fdf63f4c53d38c9.json)<br>次の記録: [結果 13556](README.md#record-a8d33ad267a142ca8d5680fe451f7325)、[行動 13557](README.md#record-34f8cd4d49aa467293ba0506f25f9d26) |
| <a id="record-a8d33ad267a142ca8d5680fe451f7325"></a>[結果 13556](README.md#record-a8d33ad267a142ca8d5680fe451f7325)<br>2026-12-05T12:55:55.640961+00:00（記録時刻）<br>[親 &#35;3538](../README.md) / [担当 &#35;3610](../child-3610/README.md) / [ターン 1](../child-3610/d-87f2cbb4b3c24e079386e20d7d973373/turn-0001/README.md) | worker&#95;logs.reject-unstarted: delegation&#95;key=d-87f2cbb4b3c24e079386e20d7d973373<br>ターン: 1<br>状態: worker&#95;failed<br>段階: not&#95;started<br>main保存確認: いいえ<br>エラー: runner&#95;not&#95;started<br>failure / machine<br>親の確認未記録<br>最終報告の観測対象外（記録された理由による）<br>起動前拒否 / 最終報告の有無は未確認 / 公開保留（観測時点）<br>前回との差: コード: 未確認 / 実行条件: 未確認 / 指示: 未確認 / 要件: 未確認 / 確認済み範囲: 未確認 | 未判断 | 判断待ち | [記録本文](event-a8d33ad267a142ca8d5680fe451f7325.json)<br>根拠非公開・記録不足: capture&#95;source=worker&#95;logs.reject-unstarted; artifact=worker-log journal publication view; content&#95;sha256=7e6342a67e45fa76e9fbb7a7b4d28db9e0e013e16c6cd6c67dac1d68fb9c4144; private evidence<br>前の記録: [行動 13555](README.md#record-73e86072ddc5455f9fdf63f4c53d38c9)<br>次の記録: [行動 13557](README.md#record-34f8cd4d49aa467293ba0506f25f9d26) |
| <a id="record-34f8cd4d49aa467293ba0506f25f9d26"></a>[行動 13557](README.md#record-34f8cd4d49aa467293ba0506f25f9d26)<br>2026-12-05T12:55:55.929664+00:00（記録時刻）<br>[親 &#35;3538](../README.md) / [担当 &#35;3610](../child-3610/README.md) / [ターン 1](../child-3610/d-87f2cbb4b3c24e079386e20d7d973373/turn-0001/README.md) | [結果 13556](README.md#record-a8d33ad267a142ca8d5680fe451f7325) | 記録不足・判断: parent decision not recorded for this operation | worker&#95;logs.reject-unstarted: ended<br>記録 / 終了（成果受入とは別） | [記録本文](event-34f8cd4d49aa467293ba0506f25f9d26.json)<br>前の記録: [行動 13555](README.md#record-73e86072ddc5455f9fdf63f4c53d38c9)、[結果 13556](README.md#record-a8d33ad267a142ca8d5680fe451f7325) |

<details><summary>反映した記録と補助情報</summary>

- [結果 13556](README.md#record-a8d33ad267a142ca8d5680fe451f7325)<br>時刻: 発生時刻: 未取得: source occurrence time unavailable / 受信時刻: 観測: 2026-12-05T12:55:55.640944+00:00 / 記録時刻: 2026-12-05T12:55:55.640961+00:00<br>補助情報（欠測と累積値を保持、加算なし）: 実効モデル: 未取得: not reported by this source / 実行秒数: 未取得: not reported by this source / 選択モデル: 未取得: not reported by this source / 使用量: 未取得: not reported by this source / 待機秒数: 未取得: not reported by this source

</details>

