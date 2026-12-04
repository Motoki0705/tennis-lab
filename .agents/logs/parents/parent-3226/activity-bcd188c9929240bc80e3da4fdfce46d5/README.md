# worker&#95;logs.reject-unstarted / 担当issue &#35;3300

結果 → 親の判断と理由 → 実際の行動 → 次の結果を、参照で辿る表示です。

反映範囲: このHEADの記録集合 3 件。記録時刻 2026-12-03T07:26:51.130061+00:00 〜 2026-12-03T07:26:51.714686+00:00。

公開待ち: このHEADのmain反映と、まだGitに無い非公開記録は `decision-log-status` で照合してください。ここでは未公開件数や最新状態を推測しません。

[上の階層](../README.md) · [親一覧](../../README.md)

3 記録 / 判断 0 件。失敗・拒否の結果: 1 件。未判断の結果: 1 件。親の確認未記録: 1 件。判断済み未実行の計画: 0 件。記録不足の最終報告: 0 件（結果イベント単位）。最終報告の観測対象外: 1 件（結果イベント単位）。

公開workerログ: 0 ターン（分母）。対応イベントあり: 0 ターン / 対応イベントなし: 0 ターン。イベントのみ: 1 ターン。和集合: 1 ターン。最終報告なし（終了・欠落の根拠あり）: 0 ターン。稼働中: 0 ターン。終了未確認: 0 ターン。最終報告あり・公開保留: 0 ターン。

対応数は公開worker3ファイルのあるターンを分母にしたものです。イベントのみのターンを加えた和集合とは分けます。対応イベントの存在は、親判断の記録・受入・網羅性を保証しません。

直近の観測（受入の判定とは別）: [結果 12208](README.md#record-93b2646057b34be085786bef8c1f35db) failure / machine: worker&#95;logs.reject-unstarted: delegation&#95;key=d-eac657d3bd6344bdb60e62b24fc063f1 / ターン: 21 / 状態: worker&#95;failed<br>[行動 12209](README.md#record-7a3d9b487abf47e8bf4808100b6fff57) 記録 / 終了（成果受入とは別）

## 全記録の詳細

| 時刻・対象 | 結果 | 親の判断と理由 | 次の行動・実行状態 | 根拠 |
| --- | --- | --- | --- | --- |
| <a id="record-c944592e68ad4a9d84e581667c5cf3a2"></a>[行動 12207](README.md#record-c944592e68ad4a9d84e581667c5cf3a2)<br>2026-12-03T07:26:51.130061+00:00（記録時刻）<br>[親 &#35;3226](../README.md) / [担当 &#35;3300](../child-3300/README.md) / [ターン 21](../child-3300/d-eac657d3bd6344bdb60e62b24fc063f1/turn-0021/README.md) | [結果 12208](README.md#record-93b2646057b34be085786bef8c1f35db) | 記録不足・判断: parent decision not recorded for this operation | worker&#95;logs.reject-unstarted: requested<br>記録 / 要求済み・実行未確認 | [記録本文](event-c944592e68ad4a9d84e581667c5cf3a2.json)<br>次の記録: [結果 12208](README.md#record-93b2646057b34be085786bef8c1f35db)、[行動 12209](README.md#record-7a3d9b487abf47e8bf4808100b6fff57) |
| <a id="record-93b2646057b34be085786bef8c1f35db"></a>[結果 12208](README.md#record-93b2646057b34be085786bef8c1f35db)<br>2026-12-03T07:26:51.421434+00:00（記録時刻）<br>[親 &#35;3226](../README.md) / [担当 &#35;3300](../child-3300/README.md) / [ターン 21](../child-3300/d-eac657d3bd6344bdb60e62b24fc063f1/turn-0021/README.md) | worker&#95;logs.reject-unstarted: delegation&#95;key=d-eac657d3bd6344bdb60e62b24fc063f1<br>ターン: 21<br>状態: worker&#95;failed<br>段階: not&#95;started<br>main保存確認: いいえ<br>エラー: runner&#95;not&#95;started<br>failure / machine<br>親の確認未記録<br>最終報告の観測対象外（記録された理由による）<br>起動前拒否 / 最終報告の有無は未確認 / 公開保留（観測時点）<br>前回との差: コード: 未確認 / 実行条件: 未確認 / 指示: 未確認 / 要件: 未確認 / 確認済み範囲: 未確認 | 未判断 | 判断待ち | [記録本文](event-93b2646057b34be085786bef8c1f35db.json)<br>根拠非公開・記録不足: capture&#95;source=worker&#95;logs.reject-unstarted; artifact=worker-log journal publication view; content&#95;sha256=818cfce0c590771ce1b1bce7c31aca27010d3fdb72dc2b1e8528a682204b51d0; private evidence<br>前の記録: [行動 12207](README.md#record-c944592e68ad4a9d84e581667c5cf3a2)<br>次の記録: [行動 12209](README.md#record-7a3d9b487abf47e8bf4808100b6fff57) |
| <a id="record-7a3d9b487abf47e8bf4808100b6fff57"></a>[行動 12209](README.md#record-7a3d9b487abf47e8bf4808100b6fff57)<br>2026-12-03T07:26:51.714686+00:00（記録時刻）<br>[親 &#35;3226](../README.md) / [担当 &#35;3300](../child-3300/README.md) / [ターン 21](../child-3300/d-eac657d3bd6344bdb60e62b24fc063f1/turn-0021/README.md) | [結果 12208](README.md#record-93b2646057b34be085786bef8c1f35db) | 記録不足・判断: parent decision not recorded for this operation | worker&#95;logs.reject-unstarted: ended<br>記録 / 終了（成果受入とは別） | [記録本文](event-7a3d9b487abf47e8bf4808100b6fff57.json)<br>前の記録: [行動 12207](README.md#record-c944592e68ad4a9d84e581667c5cf3a2)、[結果 12208](README.md#record-93b2646057b34be085786bef8c1f35db) |

<details><summary>反映した記録と補助情報</summary>

- [結果 12208](README.md#record-93b2646057b34be085786bef8c1f35db)<br>時刻: 発生時刻: 未取得: source occurrence time unavailable / 受信時刻: 観測: 2026-12-03T07:26:51.421416+00:00 / 記録時刻: 2026-12-03T07:26:51.421434+00:00<br>補助情報（欠測と累積値を保持、加算なし）: 実効モデル: 未取得: not reported by this source / 実行秒数: 未取得: not reported by this source / 選択モデル: 未取得: not reported by this source / 使用量: 未取得: not reported by this source / 待機秒数: 未取得: not reported by this source

</details>

