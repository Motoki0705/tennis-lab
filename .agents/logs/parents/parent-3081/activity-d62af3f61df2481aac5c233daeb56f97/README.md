# worker&#95;logs.receive / 担当issue &#35;3095

結果 → 親の判断と理由 → 実際の行動 → 次の結果を、参照で辿る表示です。

反映範囲: このHEADの記録集合 3 件。記録時刻 2026-12-02T08:00:52.035553+00:00 〜 2026-12-02T08:00:52.561895+00:00。

公開待ち: このHEADのmain反映と、まだGitに無い非公開記録は `decision-log-status` で照合してください。ここでは未公開件数や最新状態を推測しません。

[上の階層](../README.md) · [親一覧](../../README.md)

3 記録 / 判断 0 件。失敗・拒否の結果: 1 件。未判断の結果: 1 件。親の確認未記録: 1 件。判断済み未実行の計画: 0 件。記録不足の最終報告: 1 件（結果イベント単位）。最終報告の観測対象外: 0 件（結果イベント単位）。

公開workerログ: 0 ターン（分母）。対応イベントあり: 0 ターン / 対応イベントなし: 0 ターン。イベントのみ: 1 ターン。和集合: 1 ターン。最終報告なし（終了・欠落の根拠あり）: 1 ターン。稼働中: 0 ターン。終了未確認: 0 ターン。最終報告あり・公開保留: 0 ターン。

対応数は公開worker3ファイルのあるターンを分母にしたものです。イベントのみのターンを加えた和集合とは分けます。対応イベントの存在は、親判断の記録・受入・網羅性を保証しません。

直近の観測（受入の判定とは別）: [結果 412](README.md#record-895ca25cfa9a4e02997913b6f7aab569) failure / machine: worker&#95;logs.receive: delegation&#95;key=d-405f996960ac4d89b0925d55c4b32a5c / ターン: 4 / 状態: worker&#95;failed<br>[行動 413](README.md#record-5bdd35c30ad94203a737a208a1ab8853) 記録 / 終了（成果受入とは別）

## 全記録の詳細

| 時刻・対象 | 結果 | 親の判断と理由 | 次の行動・実行状態 | 根拠 |
| --- | --- | --- | --- | --- |
| <a id="record-f70cda31cbd341f3a436323dad463840"></a>[行動 411](README.md#record-f70cda31cbd341f3a436323dad463840)<br>2026-12-02T08:00:52.035553+00:00（記録時刻）<br>[親 &#35;3081](../README.md) / [担当 &#35;3095](../child-3095/README.md) / [ターン 4](../child-3095/d-405f996960ac4d89b0925d55c4b32a5c/turn-0004/README.md) | [結果 412](README.md#record-895ca25cfa9a4e02997913b6f7aab569) | 記録不足・判断: parent decision not recorded for this operation | worker&#95;logs.receive: requested<br>記録 / 要求済み・実行未確認 | [記録本文](event-f70cda31cbd341f3a436323dad463840.json)<br>次の記録: [結果 412](README.md#record-895ca25cfa9a4e02997913b6f7aab569)、[行動 413](README.md#record-5bdd35c30ad94203a737a208a1ab8853) |
| <a id="record-895ca25cfa9a4e02997913b6f7aab569"></a>[結果 412](README.md#record-895ca25cfa9a4e02997913b6f7aab569)<br>2026-12-02T08:00:52.289730+00:00（記録時刻）<br>[親 &#35;3081](../README.md) / [担当 &#35;3095](../child-3095/README.md) / [ターン 4](../child-3095/d-405f996960ac4d89b0925d55c4b32a5c/turn-0004/README.md) | worker&#95;logs.receive: delegation&#95;key=d-405f996960ac4d89b0925d55c4b32a5c<br>ターン: 4<br>状態: worker&#95;failed<br>段階: awaiting&#95;final<br>main保存確認: いいえ<br>エラー: worker&#95;failed<br>failure / machine<br>親の確認未記録<br>記録不足・最終報告: missing&#95;final<br>終了確認 / 最終報告なし（終了・欠落の根拠あり） / 公開保留（観測時点）<br>前回との差: コード: 未確認 / 実行条件: 未確認 / 指示: 未確認 / 要件: 未確認 / 確認済み範囲: 未確認 | 未判断 | 判断待ち | [記録本文](event-895ca25cfa9a4e02997913b6f7aab569.json)<br>根拠非公開・記録不足: capture&#95;source=worker&#95;logs.receive; artifact=worker-log journal publication view; content&#95;sha256=51b89840940c58a977b4eaaad576956bab7ae9a3d482044c32117321127b6b19; private evidence<br>前の記録: [行動 411](README.md#record-f70cda31cbd341f3a436323dad463840)<br>次の記録: [行動 413](README.md#record-5bdd35c30ad94203a737a208a1ab8853) |
| <a id="record-5bdd35c30ad94203a737a208a1ab8853"></a>[行動 413](README.md#record-5bdd35c30ad94203a737a208a1ab8853)<br>2026-12-02T08:00:52.561895+00:00（記録時刻）<br>[親 &#35;3081](../README.md) / [担当 &#35;3095](../child-3095/README.md) / [ターン 4](../child-3095/d-405f996960ac4d89b0925d55c4b32a5c/turn-0004/README.md) | [結果 412](README.md#record-895ca25cfa9a4e02997913b6f7aab569) | 記録不足・判断: parent decision not recorded for this operation | worker&#95;logs.receive: ended<br>記録 / 終了（成果受入とは別） | [記録本文](event-5bdd35c30ad94203a737a208a1ab8853.json)<br>前の記録: [行動 411](README.md#record-f70cda31cbd341f3a436323dad463840)、[結果 412](README.md#record-895ca25cfa9a4e02997913b6f7aab569) |

<details><summary>反映した記録と補助情報</summary>

- [結果 412](README.md#record-895ca25cfa9a4e02997913b6f7aab569)<br>時刻: 発生時刻: 未取得: source occurrence time unavailable / 受信時刻: 観測: 2026-12-02T08:00:52.289712+00:00 / 記録時刻: 2026-12-02T08:00:52.289730+00:00<br>補助情報（欠測と累積値を保持、加算なし）: 実効モデル: 未取得: not reported by this source / 実行秒数: 未取得: not reported by this source / 選択モデル: 未取得: not reported by this source / 使用量: 未取得: not reported by this source / 待機秒数: 未取得: not reported by this source

</details>

