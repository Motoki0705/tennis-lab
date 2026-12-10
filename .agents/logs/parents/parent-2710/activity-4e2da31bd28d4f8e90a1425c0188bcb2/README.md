# parent.run-worker / 担当issue &#35;2710

結果 → 親の判断と理由 → 実際の行動 → 次の結果を、参照で辿る表示です。

反映範囲: このHEADの記録集合 3 件。記録時刻 2026-12-04T13:23:50.513034+00:00 〜 2026-12-04T13:23:51.070404+00:00。

公開待ち: このHEADのmain反映と、まだGitに無い非公開記録は `decision-log-status` で照合してください。ここでは未公開件数や最新状態を推測しません。

[上の階層](../README.md) · [親一覧](../../README.md)

3 記録 / 判断 0 件。失敗・拒否の結果: 1 件。未判断の結果: 1 件。親の確認未記録: 1 件。判断済み未実行の計画: 0 件。記録不足の最終報告: 0 件（結果イベント単位）。最終報告の観測対象外: 1 件（結果イベント単位）。

公開workerログ: 1 ターン（分母）。対応イベントあり: 1 ターン / 対応イベントなし: 0 ターン。イベントのみ: 0 ターン。和集合: 1 ターン。最終報告なし（終了・欠落の根拠あり）: 0 ターン。稼働中: 0 ターン。終了未確認: 0 ターン。最終報告あり・公開保留: 0 ターン。

対応数は公開worker3ファイルのあるターンを分母にしたものです。イベントのみのターンを加えた和集合とは分けます。対応イベントの存在は、親判断の記録・受入・網羅性を保証しません。

直近の観測（受入の判定とは別）: [結果 476](README.md#record-d2cfc5f8d01948c9923ae8ac7f4e788c) rejected / machine: parent.run-worker: rejected before execution / ValueError / details in private evidence<br>[行動 477](README.md#record-e9de2bda749d42d985fa0fe777f3f24f) 同じAIの継続 / 起動前拒否

## 全記録の詳細

| 時刻・対象 | 結果 | 親の判断と理由 | 次の行動・実行状態 | 根拠 |
| --- | --- | --- | --- | --- |
| <a id="record-806294b93a0c4834bb30c9232e780652"></a>[行動 475](README.md#record-806294b93a0c4834bb30c9232e780652)<br>2026-12-04T13:23:50.513034+00:00（記録時刻）<br>[親 &#35;2710](../README.md) / [担当 &#35;2710](../child-2710/README.md) / [ターン 20](../child-2710/d-660e103425cd4aaa8df31f105f80dd87/turn-0020/README.md) | [結果 476](README.md#record-d2cfc5f8d01948c9923ae8ac7f4e788c) | [判断 471](../activity-eee5f667961a474bbb06c1aa3d3acbf8/README.md#record-238d2303132a4c5aa5b9e1c3fbc5abb7) | parent.run-worker: requested<br>同じAIの継続 / 要求済み・実行未確認 | [記録本文](event-806294b93a0c4834bb30c9232e780652.json)<br>前の記録: [判断 471](../activity-eee5f667961a474bbb06c1aa3d3acbf8/README.md#record-238d2303132a4c5aa5b9e1c3fbc5abb7)<br>次の記録: [結果 476](README.md#record-d2cfc5f8d01948c9923ae8ac7f4e788c)、[行動 477](README.md#record-e9de2bda749d42d985fa0fe777f3f24f) |
| <a id="record-d2cfc5f8d01948c9923ae8ac7f4e788c"></a>[結果 476](README.md#record-d2cfc5f8d01948c9923ae8ac7f4e788c)<br>2026-12-04T13:23:50.755023+00:00（記録時刻）<br>[親 &#35;2710](../README.md) / [担当 &#35;2710](../child-2710/README.md) / [ターン 20](../child-2710/d-660e103425cd4aaa8df31f105f80dd87/turn-0020/README.md) | parent.run-worker: rejected before execution<br>ValueError<br>details in private evidence<br>rejected / machine<br>親の確認未記録<br>最終報告の観測対象外（記録された理由による）<br>前回との差: コード: 未確認 / 実行条件: 未確認 / 指示: 未確認 / 要件: 未確認 / 確認済み範囲: 未確認 | 未判断 | 判断待ち | [記録本文](event-d2cfc5f8d01948c9923ae8ac7f4e788c.json)<br>根拠非公開・記録不足: capture&#95;source=parent.run-worker; artifact=command response; content&#95;sha256=203cda31eaa2808d718637865b87dca52c1aae24e37eb6546210a566b3a33eea; private evidence<br>前の記録: [行動 475](README.md#record-806294b93a0c4834bb30c9232e780652)<br>次の記録: [行動 477](README.md#record-e9de2bda749d42d985fa0fe777f3f24f) |
| <a id="record-e9de2bda749d42d985fa0fe777f3f24f"></a>[行動 477](README.md#record-e9de2bda749d42d985fa0fe777f3f24f)<br>2026-12-04T13:23:51.070404+00:00（記録時刻）<br>[親 &#35;2710](../README.md) / [担当 &#35;2710](../child-2710/README.md) / [ターン 20](../child-2710/d-660e103425cd4aaa8df31f105f80dd87/turn-0020/README.md) | [結果 476](README.md#record-d2cfc5f8d01948c9923ae8ac7f4e788c) | [判断 471](../activity-eee5f667961a474bbb06c1aa3d3acbf8/README.md#record-238d2303132a4c5aa5b9e1c3fbc5abb7) | parent.run-worker: rejected&#95;before&#95;start<br>同じAIの継続 / 起動前拒否 | [記録本文](event-e9de2bda749d42d985fa0fe777f3f24f.json)<br>前の記録: [判断 471](../activity-eee5f667961a474bbb06c1aa3d3acbf8/README.md#record-238d2303132a4c5aa5b9e1c3fbc5abb7)、[行動 475](README.md#record-806294b93a0c4834bb30c9232e780652)、[結果 476](README.md#record-d2cfc5f8d01948c9923ae8ac7f4e788c) |

<details><summary>反映した記録と補助情報</summary>

- [結果 476](README.md#record-d2cfc5f8d01948c9923ae8ac7f4e788c)<br>時刻: 発生時刻: 未取得: source occurrence time unavailable / 受信時刻: 観測: 2026-12-04T13:23:50.755008+00:00 / 記録時刻: 2026-12-04T13:23:50.755023+00:00<br>補助情報（欠測と累積値を保持、加算なし）: 実効モデル: 未取得: not reported by this source / 実行秒数: 未取得: not reported by this source / 選択モデル: 未取得: not reported by this source / 使用量: 未取得: not reported by this source / 待機秒数: 未取得: not reported by this source

</details>

