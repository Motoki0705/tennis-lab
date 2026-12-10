# 担当issue &#35;3088 のターン 4

結果 → 親の判断と理由 → 実際の行動 → 次の結果を、参照で辿る表示です。

反映範囲: このHEADの記録集合 8 件。記録時刻 2026-12-01T09:21:01.985692+00:00 〜 2026-12-01T09:21:05.416106+00:00。

公開待ち: このHEADのmain反映と、まだGitに無い非公開記録は `decision-log-status` で照合してください。ここでは未公開件数や最新状態を推測しません。

[上の階層](../README.md) · [親一覧](../../../../README.md)

8 記録 / 判断 0 件。失敗・拒否の結果: 3 件。未判断の結果: 3 件。親の確認未記録: 3 件。判断済み未実行の計画: 0 件。記録不足の最終報告: 1 件（結果イベント単位）。最終報告の観測対象外: 2 件（結果イベント単位）。

公開workerログ: 0 ターン（分母）。対応イベントあり: 0 ターン / 対応イベントなし: 0 ターン。イベントのみ: 1 ターン。和集合: 1 ターン。最終報告なし（終了・欠落の根拠あり）: 0 ターン。稼働中: 0 ターン。終了未確認: 0 ターン。最終報告あり・公開保留: 0 ターン。

対応数は公開worker3ファイルのあるターンを分母にしたものです。イベントのみのターンを加えた和集合とは分けます。対応イベントの存在は、親判断の記録・受入・網羅性を保証しません。

直近の観測（受入の判定とは別）: [結果 137](../../../activity-520ac5fa30da44a2ae97173b74995351/README.md#record-c726bbd467d747c8b1d5aee84d5e57fc) rejected / machine: parent.run-worker: rejected / 担当issue: 3088 / 終了値: 75 / launch&#95;state: capacity&#95;deferred<br>[行動 138](../../../activity-520ac5fa30da44a2ae97173b74995351/README.md#record-54fac266828743f4b416e8f86c77616e) 同じAIの継続 / 起動前拒否

## 活動別の結果と判断

| 対象・期間 | 件数と未確認 | 最新の記録 |
| --- | --- | --- |
| [worker&#95;logs.reject-unstarted / 担当issue &#35;3088](../../../activity-72d5ae7a1ec5490e98a6e66af9922d72/README.md)<br>2026-12-01T09:21:05.029852+00:00 〜 2026-12-01T09:21:05.173706+00:00 | 3 記録 / 判断 0 件。失敗・拒否の結果: 1 件。未判断の結果: 1 件。親の確認未記録: 1 件。判断済み未実行の計画: 0 件。記録不足の最終報告: 0 件（結果イベント単位）。最終報告の観測対象外: 1 件（結果イベント単位）。<br>公開workerログ: 0 ターン（分母）。対応イベントあり: 0 ターン / 対応イベントなし: 0 ターン。イベントのみ: 1 ターン。和集合: 1 ターン。最終報告なし（終了・欠落の根拠あり）: 0 ターン。稼働中: 0 ターン。終了未確認: 0 ターン。最終報告あり・公開保留: 0 ターン。 | [結果 133](../../../activity-72d5ae7a1ec5490e98a6e66af9922d72/README.md#record-8f2c80d5bb214ff1af5184639690b380) failure / machine: worker&#95;logs.reject-unstarted: delegation&#95;key=d-31f74e9be49f4c2dafe9614cc1acd67f / ターン: 4 / 状態: worker&#95;failed<br>[行動 135](../../../activity-72d5ae7a1ec5490e98a6e66af9922d72/README.md#record-67a5b584636d4d6197210dfef50374c0) 記録 / 終了（成果受入とは別） |
| [parent.run-worker・runner.result / 担当issue &#35;3088](../../../activity-520ac5fa30da44a2ae97173b74995351/README.md)<br>2026-12-01T09:21:01.985692+00:00 〜 2026-12-01T09:21:05.416106+00:00 | 5 記録 / 判断 0 件。失敗・拒否の結果: 2 件。未判断の結果: 2 件。親の確認未記録: 2 件。判断済み未実行の計画: 0 件。記録不足の最終報告: 1 件（結果イベント単位）。最終報告の観測対象外: 1 件（結果イベント単位）。<br>公開workerログ: 0 ターン（分母）。対応イベントあり: 0 ターン / 対応イベントなし: 0 ターン。イベントのみ: 1 ターン。和集合: 1 ターン。最終報告なし（終了・欠落の根拠あり）: 0 ターン。稼働中: 0 ターン。終了未確認: 0 ターン。最終報告あり・公開保留: 0 ターン。 | [結果 137](../../../activity-520ac5fa30da44a2ae97173b74995351/README.md#record-c726bbd467d747c8b1d5aee84d5e57fc) rejected / machine: parent.run-worker: rejected / 担当issue: 3088 / 終了値: 75 / launch&#95;state: capacity&#95;deferred<br>[行動 138](../../../activity-520ac5fa30da44a2ae97173b74995351/README.md#record-54fac266828743f4b416e8f86c77616e) 同じAIの継続 / 起動前拒否 |

workerログ3ファイルはこのHEADに未収録。公開待ち・記録不足・ターン種別は未確認。

| 実行（観測時点） | 最終報告 | 公開の所在 | 根拠 |
| --- | --- | --- | --- |
| 起動前拒否 | 最終報告の有無は未確認 | 公開保留（観測時点）<br>段階: not&#95;started<br>理由: runner&#95;not&#95;started | 根拠非公開・記録不足: capture&#95;source=runner.result; artifact=result.json; content&#95;sha256=789003842d29640d0a74307d1aef13b4ec0cf6dc9f188965f80776153a4caf7b; private evidence<br>根拠非公開・記録不足: capture&#95;source=worker&#95;logs.observation; artifact=fixed worker journal snapshot; content&#95;sha256=6690d6d207e76720e56ff5af706104e298013d2a5f64b0c460a5655523d53966; private evidence |

