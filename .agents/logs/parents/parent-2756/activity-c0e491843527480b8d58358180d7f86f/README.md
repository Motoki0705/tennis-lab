# worker&#95;logs.receive / 担当issue &#35;2788

結果 → 親の判断と理由 → 実際の行動 → 次の結果を、参照で辿る表示です。

反映範囲: このHEADの記録集合 3 件。記録時刻 2026-11-29T04:29:14.118589+00:00 〜 2026-11-29T04:29:17.798342+00:00。

公開待ち: このHEADのmain反映と、まだGitに無い非公開記録は `decision-log-status` で照合してください。ここでは未公開件数や最新状態を推測しません。

[上の階層](../README.md) · [親一覧](../../README.md)

3 記録 / 判断 0 件。失敗・拒否の結果: 0 件。未判断の結果: 1 件。親の確認未記録: 1 件。判断済み未実行の計画: 0 件。記録不足の最終報告: 0 件（結果イベント単位）。最終報告の観測対象外: 0 件（結果イベント単位）。

公開workerログ: 1 ターン（分母）。対応イベントあり: 1 ターン / 対応イベントなし: 0 ターン。イベントのみ: 0 ターン。和集合: 1 ターン。最終報告なし（終了・欠落の根拠あり）: 0 ターン。稼働中: 0 ターン。終了未確認: 0 ターン。最終報告あり・公開保留: 0 ターン。

対応数は公開worker3ファイルのあるターンを分母にしたものです。イベントのみのターンを加えた和集合とは分けます。対応イベントの存在は、親判断の記録・受入・網羅性を保証しません。

直近の観測（受入の判定とは別）: [結果 401](README.md#record-527a6dc5eaa744e2a54ea336d3d12b09) partial / machine: worker&#95;logs.receive: delegation&#95;key=d-33a81e5994474aeaa76b89d4d22e6b8b / ターン: 8 / 状態: ready<br>[行動 402](README.md#record-edcf1d258e844643ba1463272bd3f33b) 記録 / 終了（成果受入とは別）

## 全記録の詳細

| 時刻・対象 | 結果 | 親の判断と理由 | 次の行動・実行状態 | 根拠 |
| --- | --- | --- | --- | --- |
| <a id="record-02af404defd64e6f8276e674dd4d8563"></a>[行動 400](README.md#record-02af404defd64e6f8276e674dd4d8563)<br>2026-11-29T04:29:14.118589+00:00（記録時刻）<br>[親 &#35;2756](../README.md) / [担当 &#35;2788](../child-2788/README.md) / [ターン 8](../child-2788/d-33a81e5994474aeaa76b89d4d22e6b8b/turn-0008/README.md) | [結果 401](README.md#record-527a6dc5eaa744e2a54ea336d3d12b09) | 記録不足・判断: parent decision not recorded for this operation | worker&#95;logs.receive: requested<br>記録 / 要求済み・実行未確認 | [記録本文](event-02af404defd64e6f8276e674dd4d8563.json)<br>次の記録: [結果 401](README.md#record-527a6dc5eaa744e2a54ea336d3d12b09)、[行動 402](README.md#record-edcf1d258e844643ba1463272bd3f33b) |
| <a id="record-527a6dc5eaa744e2a54ea336d3d12b09"></a>[結果 401](README.md#record-527a6dc5eaa744e2a54ea336d3d12b09)<br>2026-11-29T04:29:16.252602+00:00（記録時刻）<br>[親 &#35;2756](../README.md) / [担当 &#35;2788](../child-2788/README.md) / [ターン 8](../child-2788/d-33a81e5994474aeaa76b89d4d22e6b8b/turn-0008/README.md) | worker&#95;logs.receive: delegation&#95;key=d-33a81e5994474aeaa76b89d4d22e6b8b<br>ターン: 8<br>状態: ready<br>段階: receipt&#95;verified<br>main保存確認: いいえ<br>エラー: 記録値なし<br>partial / machine<br>親の確認未記録<br>最終報告あり: 根拠非公開・記録不足: capture&#95;source=worker&#95;logs.receive; artifact=fixed final receipt; content&#95;sha256=7d5184c61ee61ec836ee8c243417533bd9e09a8e3b7ad31931d29224d471dd8c; private evidence<br>終了確認 / 最終報告あり / 公開保留（観測時点）<br>前回との差: コード: 未確認 / 実行条件: 未確認 / 指示: 未確認 / 要件: 未確認 / 確認済み範囲: 未確認 | 未判断 | 判断待ち | [記録本文](event-527a6dc5eaa744e2a54ea336d3d12b09.json)<br>根拠非公開・記録不足: capture&#95;source=worker&#95;logs.receive; artifact=worker-log journal publication view; content&#95;sha256=ace6125e818a9b9cdb54fec0f238da6dff4eabd50cda21b936c8010de5ba0378; private evidence<br>前の記録: [行動 400](README.md#record-02af404defd64e6f8276e674dd4d8563)<br>次の記録: [行動 402](README.md#record-edcf1d258e844643ba1463272bd3f33b)、[結果 433](../activity-07b48d83430d41968799b187dd98e887/README.md#record-fd8dd2c2ef3f4b6ca1fe0719e1a4df82) |
| <a id="record-edcf1d258e844643ba1463272bd3f33b"></a>[行動 402](README.md#record-edcf1d258e844643ba1463272bd3f33b)<br>2026-11-29T04:29:17.798342+00:00（記録時刻）<br>[親 &#35;2756](../README.md) / [担当 &#35;2788](../child-2788/README.md) / [ターン 8](../child-2788/d-33a81e5994474aeaa76b89d4d22e6b8b/turn-0008/README.md) | [結果 401](README.md#record-527a6dc5eaa744e2a54ea336d3d12b09) | 記録不足・判断: parent decision not recorded for this operation | worker&#95;logs.receive: ended<br>記録 / 終了（成果受入とは別） | [記録本文](event-edcf1d258e844643ba1463272bd3f33b.json)<br>前の記録: [行動 400](README.md#record-02af404defd64e6f8276e674dd4d8563)、[結果 401](README.md#record-527a6dc5eaa744e2a54ea336d3d12b09) |

<details><summary>反映した記録と補助情報</summary>

- [結果 401](README.md#record-527a6dc5eaa744e2a54ea336d3d12b09)<br>時刻: 発生時刻: 未取得: source occurrence time unavailable / 受信時刻: 観測: 2026-11-29T04:29:16.252584+00:00 / 記録時刻: 2026-11-29T04:29:16.252602+00:00<br>補助情報（欠測と累積値を保持、加算なし）: 実効モデル: 未取得: not reported by this source / 実行秒数: 未取得: not reported by this source / 選択モデル: 未取得: not reported by this source / 使用量: 未取得: not reported by this source / 待機秒数: 未取得: not reported by this source

</details>

