# worker&#95;logs.receive / 担当issue &#35;3721

結果 → 親の判断と理由 → 実際の行動 → 次の結果を、参照で辿る表示です。

反映範囲: このHEADの記録集合 3 件。記録時刻 2026-12-07T10:51:56.156046+00:00 〜 2026-12-07T10:51:56.460487+00:00。

公開待ち: このHEADのmain反映と、まだGitに無い非公開記録は `decision-log-status` で照合してください。ここでは未公開件数や最新状態を推測しません。

[上の階層](../README.md) · [親一覧](../../README.md)

3 記録 / 判断 0 件。失敗・拒否の結果: 0 件。未判断の結果: 1 件。親の確認未記録: 1 件。判断済み未実行の計画: 0 件。記録不足の最終報告: 0 件（結果イベント単位）。最終報告の観測対象外: 0 件（結果イベント単位）。

公開workerログ: 1 ターン（分母）。対応イベントあり: 1 ターン / 対応イベントなし: 0 ターン。イベントのみ: 0 ターン。和集合: 1 ターン。最終報告なし（終了・欠落の根拠あり）: 0 ターン。稼働中: 0 ターン。終了未確認: 0 ターン。最終報告あり・公開保留: 0 ターン。

対応数は公開worker3ファイルのあるターンを分母にしたものです。イベントのみのターンを加えた和集合とは分けます。対応イベントの存在は、親判断の記録・受入・網羅性を保証しません。

直近の観測（受入の判定とは別）: [結果 320](README.md#record-a784ed84658743d3b40b9addbb67e044) partial / machine: worker&#95;logs.receive: delegation&#95;key=d-00c8309e2b3d4336a3e1e29d23010ece / ターン: 4 / 状態: ready<br>[行動 321](README.md#record-438298663fc04bf5a2bd63013017ece0) 記録 / 終了（成果受入とは別）

## 全記録の詳細

| 時刻・対象 | 結果 | 親の判断と理由 | 次の行動・実行状態 | 根拠 |
| --- | --- | --- | --- | --- |
| <a id="record-2fdd607731894e32842941499827a4da"></a>[行動 319](README.md#record-2fdd607731894e32842941499827a4da)<br>2026-12-07T10:51:56.156046+00:00（記録時刻）<br>[親 &#35;3700](../README.md) / [担当 &#35;3721](../child-3721/README.md) / [ターン 4](../child-3721/d-00c8309e2b3d4336a3e1e29d23010ece/turn-0004/README.md) | [結果 320](README.md#record-a784ed84658743d3b40b9addbb67e044) | 記録不足・判断: parent decision not recorded for this operation | worker&#95;logs.receive: requested<br>記録 / 要求済み・実行未確認 | [記録本文](event-2fdd607731894e32842941499827a4da.json)<br>次の記録: [結果 320](README.md#record-a784ed84658743d3b40b9addbb67e044)、[行動 321](README.md#record-438298663fc04bf5a2bd63013017ece0) |
| <a id="record-a784ed84658743d3b40b9addbb67e044"></a>[結果 320](README.md#record-a784ed84658743d3b40b9addbb67e044)<br>2026-12-07T10:51:56.313244+00:00（記録時刻）<br>[親 &#35;3700](../README.md) / [担当 &#35;3721](../child-3721/README.md) / [ターン 4](../child-3721/d-00c8309e2b3d4336a3e1e29d23010ece/turn-0004/README.md) | worker&#95;logs.receive: delegation&#95;key=d-00c8309e2b3d4336a3e1e29d23010ece<br>ターン: 4<br>状態: ready<br>段階: receipt&#95;verified<br>main保存確認: いいえ<br>エラー: 記録値なし<br>partial / machine<br>親の確認未記録<br>最終報告あり: 根拠非公開・記録不足: capture&#95;source=worker&#95;logs.receive; artifact=fixed final receipt; content&#95;sha256=8a450d073421526a7341cb6f78e3fa20f66acd023ad5515d397bc0adcca45016; private evidence<br>終了確認 / 最終報告あり / 公開保留（観測時点）<br>前回との差: コード: 未確認 / 実行条件: 未確認 / 指示: 未確認 / 要件: 未確認 / 確認済み範囲: 未確認 | 未判断 | 判断待ち | [記録本文](event-a784ed84658743d3b40b9addbb67e044.json)<br>根拠非公開・記録不足: capture&#95;source=worker&#95;logs.receive; artifact=worker-log journal publication view; content&#95;sha256=ab2fbc878968df6d6ba210722b1a3f98d4323140a4d31bf6f55bf8e952dc9257; private evidence<br>前の記録: [行動 319](README.md#record-2fdd607731894e32842941499827a4da)<br>次の記録: [行動 321](README.md#record-438298663fc04bf5a2bd63013017ece0)、[結果 341](../activity-9cb3c0a26deb4f3da4cf3fb1d72e35b3/README.md#record-d43522e35bcc4574a8afa6578966f348) |
| <a id="record-438298663fc04bf5a2bd63013017ece0"></a>[行動 321](README.md#record-438298663fc04bf5a2bd63013017ece0)<br>2026-12-07T10:51:56.460487+00:00（記録時刻）<br>[親 &#35;3700](../README.md) / [担当 &#35;3721](../child-3721/README.md) / [ターン 4](../child-3721/d-00c8309e2b3d4336a3e1e29d23010ece/turn-0004/README.md) | [結果 320](README.md#record-a784ed84658743d3b40b9addbb67e044) | 記録不足・判断: parent decision not recorded for this operation | worker&#95;logs.receive: ended<br>記録 / 終了（成果受入とは別） | [記録本文](event-438298663fc04bf5a2bd63013017ece0.json)<br>前の記録: [行動 319](README.md#record-2fdd607731894e32842941499827a4da)、[結果 320](README.md#record-a784ed84658743d3b40b9addbb67e044) |

<details><summary>反映した記録と補助情報</summary>

- [結果 320](README.md#record-a784ed84658743d3b40b9addbb67e044)<br>時刻: 発生時刻: 未取得: source occurrence time unavailable / 受信時刻: 観測: 2026-12-07T10:51:56.313231+00:00 / 記録時刻: 2026-12-07T10:51:56.313244+00:00<br>補助情報（欠測と累積値を保持、加算なし）: 実効モデル: 未取得: not reported by this source / 実行秒数: 未取得: not reported by this source / 選択モデル: 未取得: not reported by this source / 使用量: 未取得: not reported by this source / 待機秒数: 未取得: not reported by this source

</details>

