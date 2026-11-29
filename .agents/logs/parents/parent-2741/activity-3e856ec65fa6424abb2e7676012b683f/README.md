# parent.merge-confirm / 親 &#35;2741 の直接活動

結果 → 親の判断と理由 → 実際の行動 → 次の結果を、参照で辿る表示です。

反映範囲: このHEADの記録集合 4 件。記録時刻 2026-11-29T10:11:27.621791+00:00 〜 2026-11-29T10:11:43.038153+00:00。

公開待ち: このHEADのmain反映と、まだGitに無い非公開記録は `decision-log-status` で照合してください。ここでは未公開件数や最新状態を推測しません。

[上の階層](../README.md) · [親一覧](../../README.md)

4 記録 / 判断 0 件。失敗・拒否の結果: 1 件。未判断の結果: 1 件。親の確認未記録: 1 件。判断済み未実行の計画: 0 件。記録不足の最終報告: 0 件（結果イベント単位）。最終報告の観測対象外: 1 件（結果イベント単位）。

直近の観測（受入の判定とは別）: [結果 9050](README.md#record-ca88b472ced544a2ab2e0f3dc89f2148) failure / machine: parent.merge-confirm: post-start failure / PRLeaseConflict / details in private evidence<br>[行動 9051](README.md#record-1b759bdb364544dd923922702f34ad4b) 検証 / 終了（成果受入とは別）

## 全記録の詳細

| 時刻・対象 | 結果 | 親の判断と理由 | 次の行動・実行状態 | 根拠 |
| --- | --- | --- | --- | --- |
| <a id="record-d1980532737944e288419e8f205a640b"></a>[行動 9044](README.md#record-d1980532737944e288419e8f205a640b)<br>2026-11-29T10:11:27.621791+00:00（記録時刻）<br>[親 &#35;2741](../README.md) / 親の直接活動 | 結果記録なし | 記録不足・判断: parent decision not recorded for this operation | parent.merge-confirm: requested<br>検証 / 要求済み・実行未確認 | [記録本文](event-d1980532737944e288419e8f205a640b.json)<br>次の記録: [行動 9045](README.md#record-0c7bd8666e4b4020a1b012a6509e42e2) |
| <a id="record-0c7bd8666e4b4020a1b012a6509e42e2"></a>[行動 9045](README.md#record-0c7bd8666e4b4020a1b012a6509e42e2)<br>2026-11-29T10:11:27.854249+00:00（記録時刻）<br>[親 &#35;2741](../README.md) / 親の直接活動 | [結果 9050](README.md#record-ca88b472ced544a2ab2e0f3dc89f2148) | 記録不足・判断: parent decision not recorded for this operation | parent handler entered; no AI launch implied<br>検証 / 実行中 | [記録本文](event-0c7bd8666e4b4020a1b012a6509e42e2.json)<br>前の記録: [行動 9044](README.md#record-d1980532737944e288419e8f205a640b)<br>次の記録: [結果 9050](README.md#record-ca88b472ced544a2ab2e0f3dc89f2148)、[行動 9051](README.md#record-1b759bdb364544dd923922702f34ad4b) |
| <a id="record-ca88b472ced544a2ab2e0f3dc89f2148"></a>[結果 9050](README.md#record-ca88b472ced544a2ab2e0f3dc89f2148)<br>2026-11-29T10:11:42.768930+00:00（記録時刻）<br>[親 &#35;2741](../README.md) / 親の直接活動 | parent.merge-confirm: post-start failure<br>PRLeaseConflict<br>details in private evidence<br>failure / machine<br>親の確認未記録<br>最終報告の観測対象外（記録された理由による）<br>前回との差: コード: 未確認 / 実行条件: 未確認 / 指示: 未確認 / 要件: 未確認 / 確認済み範囲: 未確認 | 未判断 | 判断待ち | [記録本文](event-ca88b472ced544a2ab2e0f3dc89f2148.json)<br>根拠非公開・記録不足: capture&#95;source=parent.merge-confirm; artifact=command response; content&#95;sha256=0ab8c15fdebf82508d8464b2b4b15a2b41afff2ecf6969e9b6990c10cc98aa69; private evidence<br>前の記録: [行動 9045](README.md#record-0c7bd8666e4b4020a1b012a6509e42e2)<br>次の記録: [行動 9051](README.md#record-1b759bdb364544dd923922702f34ad4b) |
| <a id="record-1b759bdb364544dd923922702f34ad4b"></a>[行動 9051](README.md#record-1b759bdb364544dd923922702f34ad4b)<br>2026-11-29T10:11:43.038153+00:00（記録時刻）<br>[親 &#35;2741](../README.md) / 親の直接活動 | [結果 9050](README.md#record-ca88b472ced544a2ab2e0f3dc89f2148) | 記録不足・判断: parent decision not recorded for this operation | parent.merge-confirm: ended<br>検証 / 終了（成果受入とは別） | [記録本文](event-1b759bdb364544dd923922702f34ad4b.json)<br>前の記録: [行動 9045](README.md#record-0c7bd8666e4b4020a1b012a6509e42e2)、[結果 9050](README.md#record-ca88b472ced544a2ab2e0f3dc89f2148) |

<details><summary>反映した記録と補助情報</summary>

- [結果 9050](README.md#record-ca88b472ced544a2ab2e0f3dc89f2148)<br>時刻: 発生時刻: 未取得: source occurrence time unavailable / 受信時刻: 観測: 2026-11-29T10:11:42.768913+00:00 / 記録時刻: 2026-11-29T10:11:42.768930+00:00<br>補助情報（欠測と累積値を保持、加算なし）: 実効モデル: 未取得: not reported by this source / 実行秒数: 未取得: not reported by this source / 選択モデル: 未取得: not reported by this source / 使用量: 未取得: not reported by this source / 待機秒数: 未取得: not reported by this source

</details>

