# worker&#95;logs.publish / 担当issue &#35;2785

結果 → 親の判断と理由 → 実際の行動 → 次の結果を、参照で辿る表示です。

反映範囲: このHEADの記録集合 3 件。記録時刻 2026-11-29T03:50:01.806085+00:00 〜 2026-11-29T03:50:04.758277+00:00。

公開待ち: このHEADのmain反映と、まだGitに無い非公開記録は `decision-log-status` で照合してください。ここでは未公開件数や最新状態を推測しません。

[上の階層](../README.md) · [親一覧](../../README.md)

3 記録 / 判断 0 件。失敗・拒否の結果: 1 件。未判断の結果: 1 件。親の確認未記録: 1 件。判断済み未実行の計画: 0 件。記録不足の最終報告: 0 件（結果イベント単位）。最終報告の観測対象外: 0 件（結果イベント単位）。

公開workerログ: 1 ターン（分母）。対応イベントあり: 1 ターン / 対応イベントなし: 0 ターン。イベントのみ: 0 ターン。和集合: 1 ターン。最終報告なし（終了・欠落の根拠あり）: 0 ターン。稼働中: 0 ターン。終了未確認: 0 ターン。最終報告あり・公開保留: 0 ターン。

対応数は公開worker3ファイルのあるターンを分母にしたものです。イベントのみのターンを加えた和集合とは分けます。対応イベントの存在は、親判断の記録・受入・網羅性を保証しません。

直近の観測（受入の判定とは別）: [結果 379](README.md#record-6938258d6ac1436a94a92ce2a7cbb20e) failure / machine: worker&#95;logs.publish: delegation&#95;key=d-77018be0f234498a83f8bdad7cdb7adf / ターン: 2 / 状態: blocked<br>[行動 380](README.md#record-a3debe4db07f447fb6e9b67bf243d715) 公開だけの再試行 / 終了（成果受入とは別）

## 全記録の詳細

| 時刻・対象 | 結果 | 親の判断と理由 | 次の行動・実行状態 | 根拠 |
| --- | --- | --- | --- | --- |
| <a id="record-ae85757ab5a542a88057c160df740369"></a>[行動 378](README.md#record-ae85757ab5a542a88057c160df740369)<br>2026-11-29T03:50:01.806085+00:00（記録時刻）<br>[親 &#35;2756](../README.md) / [担当 &#35;2785](../child-2785/README.md) / [ターン 2](../child-2785/d-77018be0f234498a83f8bdad7cdb7adf/turn-0002/README.md) | [結果 379](README.md#record-6938258d6ac1436a94a92ce2a7cbb20e) | 記録不足・判断: parent decision not recorded for this operation | worker&#95;logs.publish: requested<br>公開だけの再試行 / 要求済み・実行未確認 | [記録本文](event-ae85757ab5a542a88057c160df740369.json)<br>次の記録: [結果 379](README.md#record-6938258d6ac1436a94a92ce2a7cbb20e)、[行動 380](README.md#record-a3debe4db07f447fb6e9b67bf243d715) |
| <a id="record-6938258d6ac1436a94a92ce2a7cbb20e"></a>[結果 379](README.md#record-6938258d6ac1436a94a92ce2a7cbb20e)<br>2026-11-29T03:50:03.701478+00:00（記録時刻）<br>[親 &#35;2756](../README.md) / [担当 &#35;2785](../child-2785/README.md) / [ターン 2](../child-2785/d-77018be0f234498a83f8bdad7cdb7adf/turn-0002/README.md) | worker&#95;logs.publish: delegation&#95;key=d-77018be0f234498a83f8bdad7cdb7adf<br>ターン: 2<br>状態: blocked<br>段階: receipt&#95;verified<br>main保存確認: いいえ<br>エラー: worktree&#95;dirty<br>failure / machine<br>親の確認未記録<br>最終報告あり: 根拠非公開・記録不足: capture&#95;source=worker&#95;logs.receive; artifact=fixed final receipt; content&#95;sha256=f892484a0b6330adf4841baeef2d064d415ac0eb71eb38841f5714ecf8846b9f; private evidence<br>終了確認 / 最終報告あり / 公開保留（観測時点）<br>前回との差: コード: 未確認 / 実行条件: 未確認 / 指示: 未確認 / 要件: 未確認 / 確認済み範囲: 未確認 | 未判断 | 判断待ち | [記録本文](event-6938258d6ac1436a94a92ce2a7cbb20e.json)<br>根拠非公開・記録不足: capture&#95;source=worker&#95;logs.publish; artifact=worker-log journal publication view; content&#95;sha256=02810871d6b715d6ee0d74ab2a4ffb10a83690fedb8bc01f6dbcf0be8414fb7b; private evidence<br>前の記録: [行動 378](README.md#record-ae85757ab5a542a88057c160df740369)、[結果 355](../activity-a1d37bd95ce04724b5a7e155fb26997e/README.md#record-f1f1c9fe66d64979bafc7d3164396049)<br>次の記録: [行動 380](README.md#record-a3debe4db07f447fb6e9b67bf243d715)、[結果 571](../activity-a3e13c137a8b4492b019facdc3d1dbcb/README.md#record-0748c14e35cf4abfb5573e3b457b7c3f) |
| <a id="record-a3debe4db07f447fb6e9b67bf243d715"></a>[行動 380](README.md#record-a3debe4db07f447fb6e9b67bf243d715)<br>2026-11-29T03:50:04.758277+00:00（記録時刻）<br>[親 &#35;2756](../README.md) / [担当 &#35;2785](../child-2785/README.md) / [ターン 2](../child-2785/d-77018be0f234498a83f8bdad7cdb7adf/turn-0002/README.md) | [結果 379](README.md#record-6938258d6ac1436a94a92ce2a7cbb20e) | 記録不足・判断: parent decision not recorded for this operation | worker&#95;logs.publish: ended<br>公開だけの再試行 / 終了（成果受入とは別） | [記録本文](event-a3debe4db07f447fb6e9b67bf243d715.json)<br>前の記録: [行動 378](README.md#record-ae85757ab5a542a88057c160df740369)、[結果 379](README.md#record-6938258d6ac1436a94a92ce2a7cbb20e) |

<details><summary>反映した記録と補助情報</summary>

- [結果 379](README.md#record-6938258d6ac1436a94a92ce2a7cbb20e)<br>時刻: 発生時刻: 未取得: source occurrence time unavailable / 受信時刻: 観測: 2026-11-29T03:50:03.701453+00:00 / 記録時刻: 2026-11-29T03:50:03.701478+00:00<br>補助情報（欠測と累積値を保持、加算なし）: 実効モデル: 未取得: not reported by this source / 実行秒数: 未取得: not reported by this source / 選択モデル: 未取得: not reported by this source / 使用量: 未取得: not reported by this source / 待機秒数: 未取得: not reported by this source

</details>

