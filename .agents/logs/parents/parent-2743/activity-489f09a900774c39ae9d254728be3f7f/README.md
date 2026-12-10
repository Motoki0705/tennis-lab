# worker&#95;logs.receive / 担当issue &#35;2855

結果 → 親の判断と理由 → 実際の行動 → 次の結果を、参照で辿る表示です。

反映範囲: このHEADの記録集合 3 件。記録時刻 2026-12-01T14:14:33.853801+00:00 〜 2026-12-01T14:14:34.206908+00:00。

公開待ち: このHEADのmain反映と、まだGitに無い非公開記録は `decision-log-status` で照合してください。ここでは未公開件数や最新状態を推測しません。

[上の階層](../README.md) · [親一覧](../../README.md)

3 記録 / 判断 0 件。失敗・拒否の結果: 0 件。未判断の結果: 1 件。親の確認未記録: 1 件。判断済み未実行の計画: 0 件。記録不足の最終報告: 0 件（結果イベント単位）。最終報告の観測対象外: 0 件（結果イベント単位）。

公開workerログ: 1 ターン（分母）。対応イベントあり: 1 ターン / 対応イベントなし: 0 ターン。イベントのみ: 0 ターン。和集合: 1 ターン。最終報告なし（終了・欠落の根拠あり）: 0 ターン。稼働中: 0 ターン。終了未確認: 0 ターン。最終報告あり・公開保留: 0 ターン。

対応数は公開worker3ファイルのあるターンを分母にしたものです。イベントのみのターンを加えた和集合とは分けます。対応イベントの存在は、親判断の記録・受入・網羅性を保証しません。

直近の観測（受入の判定とは別）: [結果 350](README.md#record-d400986eb818451890ae3231f5641096) partial / machine: worker&#95;logs.receive: delegation&#95;key=d-baeccebbdf3e4888a3193392378a20be / ターン: 14 / 状態: ready<br>[行動 351](README.md#record-d8119fbc94ef41a3b6679555540a3797) 記録 / 終了（成果受入とは別）

## 全記録の詳細

| 時刻・対象 | 結果 | 親の判断と理由 | 次の行動・実行状態 | 根拠 |
| --- | --- | --- | --- | --- |
| <a id="record-dd60269f96104d73b4f7134601d68b08"></a>[行動 349](README.md#record-dd60269f96104d73b4f7134601d68b08)<br>2026-12-01T14:14:33.853801+00:00（記録時刻）<br>[親 &#35;2743](../README.md) / [担当 &#35;2855](../child-2855/README.md) / [ターン 14](../child-2855/d-baeccebbdf3e4888a3193392378a20be/turn-0014/README.md) | [結果 350](README.md#record-d400986eb818451890ae3231f5641096) | 記録不足・判断: parent decision not recorded for this operation | worker&#95;logs.receive: requested<br>記録 / 要求済み・実行未確認 | [記録本文](event-dd60269f96104d73b4f7134601d68b08.json)<br>次の記録: [結果 350](README.md#record-d400986eb818451890ae3231f5641096)、[行動 351](README.md#record-d8119fbc94ef41a3b6679555540a3797) |
| <a id="record-d400986eb818451890ae3231f5641096"></a>[結果 350](README.md#record-d400986eb818451890ae3231f5641096)<br>2026-12-01T14:14:34.044938+00:00（記録時刻）<br>[親 &#35;2743](../README.md) / [担当 &#35;2855](../child-2855/README.md) / [ターン 14](../child-2855/d-baeccebbdf3e4888a3193392378a20be/turn-0014/README.md) | worker&#95;logs.receive: delegation&#95;key=d-baeccebbdf3e4888a3193392378a20be<br>ターン: 14<br>状態: ready<br>段階: receipt&#95;verified<br>main保存確認: いいえ<br>エラー: 記録値なし<br>partial / machine<br>親の確認未記録<br>最終報告あり: 根拠非公開・記録不足: capture&#95;source=worker&#95;logs.receive; artifact=fixed final receipt; content&#95;sha256=144f43973fac83b97bbdfb0bb1583cab60686de56e0421e8f3dcff7f24de212c; private evidence<br>終了確認 / 最終報告あり / 公開保留（観測時点）<br>前回との差: コード: 未確認 / 実行条件: 未確認 / 指示: 未確認 / 要件: 未確認 / 確認済み範囲: 未確認 | 未判断 | 判断待ち | [記録本文](event-d400986eb818451890ae3231f5641096.json)<br>根拠非公開・記録不足: capture&#95;source=worker&#95;logs.receive; artifact=worker-log journal publication view; content&#95;sha256=5b00e7036a09f2dc56c7d1b514643b357d74fa87b2fcebb2795e2c7d4c7e224b; private evidence<br>前の記録: [行動 349](README.md#record-dd60269f96104d73b4f7134601d68b08)<br>次の記録: [行動 351](README.md#record-d8119fbc94ef41a3b6679555540a3797)、[結果 425](../activity-f4d3845d41ee4d35926ef4fc9b2ac126/README.md#record-e89ebe1ed19e463498ee10c9cb9aa38a) |
| <a id="record-d8119fbc94ef41a3b6679555540a3797"></a>[行動 351](README.md#record-d8119fbc94ef41a3b6679555540a3797)<br>2026-12-01T14:14:34.206908+00:00（記録時刻）<br>[親 &#35;2743](../README.md) / [担当 &#35;2855](../child-2855/README.md) / [ターン 14](../child-2855/d-baeccebbdf3e4888a3193392378a20be/turn-0014/README.md) | [結果 350](README.md#record-d400986eb818451890ae3231f5641096) | 記録不足・判断: parent decision not recorded for this operation | worker&#95;logs.receive: ended<br>記録 / 終了（成果受入とは別） | [記録本文](event-d8119fbc94ef41a3b6679555540a3797.json)<br>前の記録: [行動 349](README.md#record-dd60269f96104d73b4f7134601d68b08)、[結果 350](README.md#record-d400986eb818451890ae3231f5641096) |

<details><summary>反映した記録と補助情報</summary>

- [結果 350](README.md#record-d400986eb818451890ae3231f5641096)<br>時刻: 発生時刻: 未取得: source occurrence time unavailable / 受信時刻: 観測: 2026-12-01T14:14:34.044924+00:00 / 記録時刻: 2026-12-01T14:14:34.044938+00:00<br>補助情報（欠測と累積値を保持、加算なし）: 実効モデル: 未取得: not reported by this source / 実行秒数: 未取得: not reported by this source / 選択モデル: 未取得: not reported by this source / 使用量: 未取得: not reported by this source / 待機秒数: 未取得: not reported by this source

</details>

