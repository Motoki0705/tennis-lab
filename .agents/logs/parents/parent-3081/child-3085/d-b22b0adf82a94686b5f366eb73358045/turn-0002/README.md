# 担当issue &#35;3085 のターン 2

結果 → 親の判断と理由 → 実際の行動 → 次の結果を、参照で辿る表示です。

反映範囲: このHEADの記録集合 8 件。記録時刻 2026-12-01T09:21:04.825009+00:00 〜 2026-12-01T09:21:05.986637+00:00。

公開待ち: このHEADのmain反映と、まだGitに無い非公開記録は `decision-log-status` で照合してください。ここでは未公開件数や最新状態を推測しません。

[上の階層](../README.md) · [親一覧](../../../../README.md)

8 記録 / 判断 0 件。失敗・拒否の結果: 3 件。未判断の結果: 3 件。親の確認未記録: 3 件。判断済み未実行の計画: 0 件。記録不足の最終報告: 1 件（結果イベント単位）。最終報告の観測対象外: 2 件（結果イベント単位）。

公開workerログ: 0 ターン（分母）。対応イベントあり: 0 ターン / 対応イベントなし: 0 ターン。イベントのみ: 1 ターン。和集合: 1 ターン。最終報告なし（終了・欠落の根拠あり）: 0 ターン。稼働中: 0 ターン。終了未確認: 0 ターン。最終報告あり・公開保留: 0 ターン。

対応数は公開worker3ファイルのあるターンを分母にしたものです。イベントのみのターンを加えた和集合とは分けます。対応イベントの存在は、親判断の記録・受入・網羅性を保証しません。

直近の観測（受入の判定とは別）: [結果 142](../../../activity-fcdbb512e7784572abced95e390919fa/README.md#record-cc41b6d0dfcb4707ad9519fcb5e37219) rejected / machine: parent.run-worker: rejected / 担当issue: 3085 / 終了値: 75 / launch&#95;state: capacity&#95;deferred<br>[行動 143](../../../activity-fcdbb512e7784572abced95e390919fa/README.md#record-b21970f5bb684222a5107847864ab3bc) 同じAIの継続 / 起動前拒否

## 活動別の結果と判断

| 対象・期間 | 件数と未確認 | 最新の記録 |
| --- | --- | --- |
| [worker&#95;logs.reject-unstarted / 担当issue &#35;3085](../../../activity-3ce4389eb3484f09bd982cfffc19a4d1/README.md)<br>2026-12-01T09:21:05.662294+00:00 〜 2026-12-01T09:21:05.806509+00:00 | 3 記録 / 判断 0 件。失敗・拒否の結果: 1 件。未判断の結果: 1 件。親の確認未記録: 1 件。判断済み未実行の計画: 0 件。記録不足の最終報告: 0 件（結果イベント単位）。最終報告の観測対象外: 1 件（結果イベント単位）。<br>公開workerログ: 0 ターン（分母）。対応イベントあり: 0 ターン / 対応イベントなし: 0 ターン。イベントのみ: 1 ターン。和集合: 1 ターン。最終報告なし（終了・欠落の根拠あり）: 0 ターン。稼働中: 0 ターン。終了未確認: 0 ターン。最終報告あり・公開保留: 0 ターン。 | [結果 140](../../../activity-3ce4389eb3484f09bd982cfffc19a4d1/README.md#record-a7e52f8b49044e23bc123edada60036c) failure / machine: worker&#95;logs.reject-unstarted: delegation&#95;key=d-b22b0adf82a94686b5f366eb73358045 / ターン: 2 / 状態: worker&#95;failed<br>[行動 141](../../../activity-3ce4389eb3484f09bd982cfffc19a4d1/README.md#record-167303d9afe043d98b6f2b476d205cfd) 記録 / 終了（成果受入とは別） |
| [parent.run-worker・runner.result / 担当issue &#35;3085](../../../activity-fcdbb512e7784572abced95e390919fa/README.md)<br>2026-12-01T09:21:04.825009+00:00 〜 2026-12-01T09:21:05.986637+00:00 | 5 記録 / 判断 0 件。失敗・拒否の結果: 2 件。未判断の結果: 2 件。親の確認未記録: 2 件。判断済み未実行の計画: 0 件。記録不足の最終報告: 1 件（結果イベント単位）。最終報告の観測対象外: 1 件（結果イベント単位）。<br>公開workerログ: 0 ターン（分母）。対応イベントあり: 0 ターン / 対応イベントなし: 0 ターン。イベントのみ: 1 ターン。和集合: 1 ターン。最終報告なし（終了・欠落の根拠あり）: 0 ターン。稼働中: 0 ターン。終了未確認: 0 ターン。最終報告あり・公開保留: 0 ターン。 | [結果 142](../../../activity-fcdbb512e7784572abced95e390919fa/README.md#record-cc41b6d0dfcb4707ad9519fcb5e37219) rejected / machine: parent.run-worker: rejected / 担当issue: 3085 / 終了値: 75 / launch&#95;state: capacity&#95;deferred<br>[行動 143](../../../activity-fcdbb512e7784572abced95e390919fa/README.md#record-b21970f5bb684222a5107847864ab3bc) 同じAIの継続 / 起動前拒否 |

workerログ3ファイルはこのHEADに未収録。公開待ち・記録不足・ターン種別は未確認。

| 実行（観測時点） | 最終報告 | 公開の所在 | 根拠 |
| --- | --- | --- | --- |
| 起動前拒否 | 最終報告の有無は未確認 | 公開保留（観測時点）<br>段階: not&#95;started<br>理由: runner&#95;not&#95;started | 根拠非公開・記録不足: capture&#95;source=runner.result; artifact=result.json; content&#95;sha256=8fba064ead7957231410d2685ca4115e18117d0911605ac5b52dcce3cf005ea5; private evidence<br>根拠非公開・記録不足: capture&#95;source=worker&#95;logs.observation; artifact=fixed worker journal snapshot; content&#95;sha256=d021267278a056e6f7facee366ffef79f9301d53f90d4f563303db6cd3ea6a4b; private evidence |

