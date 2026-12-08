# parent.run-worker / 担当issue &#35;2440

結果 → 親の判断と理由 → 実際の行動 → 次の結果を、参照で辿る表示です。

反映範囲: このHEADの記録集合 3 件。記録時刻 2026-11-24T03:14:50.836257+00:00 〜 2026-11-24T03:14:50.983124+00:00。

公開待ち: このHEADのmain反映と、まだGitに無い非公開記録は `decision-log-status` で照合してください。ここでは未公開件数や最新状態を推測しません。

[上の階層](../README.md) · [親一覧](../../README.md)

3 記録 / 判断 0 件。失敗・拒否の結果: 1 件。未判断の結果: 1 件。親の確認未記録: 1 件。判断済み未実行の計画: 0 件。記録不足の最終報告: 0 件（結果イベント単位）。最終報告の観測対象外: 1 件（結果イベント単位）。

公開workerログ: 0 ターン（分母）。対応イベントあり: 0 ターン / 対応イベントなし: 0 ターン。イベントのみ: 1 ターン。和集合: 1 ターン。最終報告なし（終了・欠落の根拠あり）: 1 ターン。稼働中: 0 ターン。終了未確認: 0 ターン。最終報告あり・公開保留: 0 ターン。

対応数は公開worker3ファイルのあるターンを分母にしたものです。イベントのみのターンを加えた和集合とは分けます。対応イベントの存在は、親判断の記録・受入・網羅性を保証しません。

直近の観測（受入の判定とは別）: [結果 176](README.md#record-e7275edd03f04aa5b49e24f02dd7fb70) rejected / machine: parent.run-worker: rejected before execution / ValueError / details in private evidence<br>[行動 177](README.md#record-3c5b61676e5a41c284f50f8b26575021) 同じAIの継続 / 起動前拒否

## 全記録の詳細

| 時刻・対象 | 結果 | 親の判断と理由 | 次の行動・実行状態 | 根拠 |
| --- | --- | --- | --- | --- |
| <a id="record-add3dab154434618a2df88e0880570cd"></a>[行動 175](README.md#record-add3dab154434618a2df88e0880570cd)<br>2026-11-24T03:14:50.836257+00:00（記録時刻）<br>[親 &#35;1739](../README.md) / [担当 &#35;2440](../child-2440/README.md) / [ターン 3](../child-2440/d-e60900089f3441d38f067be2bddf2c63/turn-0003/README.md) | [結果 176](README.md#record-e7275edd03f04aa5b49e24f02dd7fb70) | 記録不足・判断: parent decision not recorded for this operation | parent.run-worker: requested<br>同じAIの継続 / 要求済み・実行未確認 | [記録本文](event-add3dab154434618a2df88e0880570cd.json)<br>次の記録: [結果 176](README.md#record-e7275edd03f04aa5b49e24f02dd7fb70)、[行動 177](README.md#record-3c5b61676e5a41c284f50f8b26575021) |
| <a id="record-e7275edd03f04aa5b49e24f02dd7fb70"></a>[結果 176](README.md#record-e7275edd03f04aa5b49e24f02dd7fb70)<br>2026-11-24T03:14:50.913741+00:00（記録時刻）<br>[親 &#35;1739](../README.md) / [担当 &#35;2440](../child-2440/README.md) / [ターン 3](../child-2440/d-e60900089f3441d38f067be2bddf2c63/turn-0003/README.md) | parent.run-worker: rejected before execution<br>ValueError<br>details in private evidence<br>rejected / machine<br>親の確認未記録<br>最終報告の観測対象外（記録された理由による）<br>前回との差: コード: 未確認 / 実行条件: 未確認 / 指示: 未確認 / 要件: 未確認 / 確認済み範囲: 未確認 | 未判断 | 判断待ち | [記録本文](event-e7275edd03f04aa5b49e24f02dd7fb70.json)<br>根拠非公開・記録不足: capture&#95;source=parent.run-worker; artifact=command response; content&#95;sha256=f47de9ae8b13d907dff5a792042a6671823231cbcf7b8e6d086b766e814678fd; private evidence<br>前の記録: [行動 175](README.md#record-add3dab154434618a2df88e0880570cd)、[結果 144](../activity-d4aadeb6e1c049f18fd337fe3f0db0ae/README.md#record-c1e85b6ece1f48a691f236222c9472dd)<br>次の記録: [行動 177](README.md#record-3c5b61676e5a41c284f50f8b26575021) |
| <a id="record-3c5b61676e5a41c284f50f8b26575021"></a>[行動 177](README.md#record-3c5b61676e5a41c284f50f8b26575021)<br>2026-11-24T03:14:50.983124+00:00（記録時刻）<br>[親 &#35;1739](../README.md) / [担当 &#35;2440](../child-2440/README.md) / [ターン 3](../child-2440/d-e60900089f3441d38f067be2bddf2c63/turn-0003/README.md) | [結果 176](README.md#record-e7275edd03f04aa5b49e24f02dd7fb70) | 記録不足・判断: parent decision not recorded for this operation | parent.run-worker: rejected&#95;before&#95;start<br>同じAIの継続 / 起動前拒否 | [記録本文](event-3c5b61676e5a41c284f50f8b26575021.json)<br>前の記録: [行動 175](README.md#record-add3dab154434618a2df88e0880570cd)、[結果 176](README.md#record-e7275edd03f04aa5b49e24f02dd7fb70) |

<details><summary>反映した記録と補助情報</summary>

- [結果 176](README.md#record-e7275edd03f04aa5b49e24f02dd7fb70)<br>時刻: 発生時刻: 未取得: source occurrence time unavailable / 受信時刻: 観測: 2026-11-24T03:14:50.913728+00:00 / 記録時刻: 2026-11-24T03:14:50.913741+00:00<br>補助情報（欠測と累積値を保持、加算なし）: 実効モデル: 未取得: not reported by this source / 実行秒数: 未取得: not reported by this source / 選択モデル: 未取得: not reported by this source / 使用量: 未取得: not reported by this source / 待機秒数: 未取得: not reported by this source

</details>

