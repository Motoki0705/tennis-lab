# merge&#95;gate.merge・merge&#95;gate.evaluation / 親 &#35;1990 の直接活動

結果 → 親の判断と理由 → 実際の行動 → 次の結果を、参照で辿る表示です。

反映範囲: このHEADの記録集合 4 件。記録時刻 2026-11-15T21:26:29.631414+00:00 〜 2026-11-15T21:26:40.877657+00:00。

公開待ち: このHEADのmain反映と、まだGitに無い非公開記録は `decision-log-status` で照合してください。ここでは未公開件数や最新状態を推測しません。

[上の階層](../README.md) · [親一覧](../../README.md)

4 記録 / 判断 0 件。失敗・拒否の結果: 2 件。未判断の結果: 2 件。親の確認未記録: 2 件。判断済み未実行の計画: 0 件。記録不足の最終報告: 0 件（結果イベント単位）。最終報告の観測対象外: 2 件（結果イベント単位）。

直近の観測（受入の判定とは別）: [結果 1233](README.md#record-2c65f2a069ff4b79b1f741456b37de1b) rejected / machine: merge&#95;gate.merge: auto&#95;merge=False / results: 2<br>[行動 1234](README.md#record-618280a82eba41dca077b0ec00406e72) merge / 終了（成果受入とは別）

## 全記録の詳細

| 時刻・対象 | 結果 | 親の判断と理由 | 次の行動・実行状態 | 根拠 |
| --- | --- | --- | --- | --- |
| <a id="record-fa9ca82e343f4322bbeb3f5949c78601"></a>[行動 1231](README.md#record-fa9ca82e343f4322bbeb3f5949c78601)<br>2026-11-15T21:26:29.631414+00:00（記録時刻）<br>[親 &#35;1990](../README.md) / 親の直接活動 | [結果 1232](README.md#record-a8af22db8df64f829a3302122e3c3d9e)、[結果 1233](README.md#record-2c65f2a069ff4b79b1f741456b37de1b) | 記録不足・判断: parent decision not recorded for this operation | merge&#95;gate.merge: requested<br>merge / 要求済み・実行未確認 | [記録本文](event-fa9ca82e343f4322bbeb3f5949c78601.json)<br>次の記録: [結果 1232](README.md#record-a8af22db8df64f829a3302122e3c3d9e)、[結果 1233](README.md#record-2c65f2a069ff4b79b1f741456b37de1b)、[行動 1234](README.md#record-618280a82eba41dca077b0ec00406e72) |
| <a id="record-a8af22db8df64f829a3302122e3c3d9e"></a>[結果 1232](README.md#record-a8af22db8df64f829a3302122e3c3d9e)<br>2026-11-15T21:26:40.023281+00:00（記録時刻）<br>[親 &#35;1990](../README.md) / 親の直接活動 | merge&#95;gate.evaluation: pr=2148<br>判断: blocked<br>操作: dry&#95;run<br>状態: 記録値なし<br>理由: child&#95;1990&#95;completed、review&#95;missing<br>rejected / machine<br>親の確認未記録<br>最終報告の観測対象外（記録された理由による）<br>前回との差: コード: 未確認 / 実行条件: 未確認 / 指示: 未確認 / 要件: 未確認 / 確認済み範囲: 未確認 | 未判断 | 判断待ち | [記録本文](event-a8af22db8df64f829a3302122e3c3d9e.json)<br>根拠非公開・記録不足: capture&#95;source=merge&#95;gate.merge; artifact=evaluation; content&#95;sha256=356bb74d801e7c71883557684656184e920c2727604fa28e257e9d4fcf17de5d; private evidence<br>前の記録: [行動 1231](README.md#record-fa9ca82e343f4322bbeb3f5949c78601)<br>次の記録: [結果 1233](README.md#record-2c65f2a069ff4b79b1f741456b37de1b)、[行動 1234](README.md#record-618280a82eba41dca077b0ec00406e72) |
| <a id="record-2c65f2a069ff4b79b1f741456b37de1b"></a>[結果 1233](README.md#record-2c65f2a069ff4b79b1f741456b37de1b)<br>2026-11-15T21:26:40.454048+00:00（記録時刻）<br>[親 &#35;1990](../README.md) / 親の直接活動 | merge&#95;gate.merge: auto&#95;merge=False<br>results: 2<br>rejected / machine<br>親の確認未記録<br>最終報告の観測対象外（記録された理由による）<br>前回との差: コード: 未確認 / 実行条件: 未確認 / 指示: 未確認 / 要件: 未確認 / 確認済み範囲: 未確認 | 未判断 | 判断待ち | [記録本文](event-2c65f2a069ff4b79b1f741456b37de1b.json)<br>根拠非公開・記録不足: capture&#95;source=merge&#95;gate.merge; artifact=command response; content&#95;sha256=56396df731126051037244518fe10d3637154bd03b0aae2aeb3c6a34f86664f1; private evidence<br>前の記録: [行動 1231](README.md#record-fa9ca82e343f4322bbeb3f5949c78601)、[結果 1232](README.md#record-a8af22db8df64f829a3302122e3c3d9e)<br>次の記録: [行動 1234](README.md#record-618280a82eba41dca077b0ec00406e72) |
| <a id="record-618280a82eba41dca077b0ec00406e72"></a>[行動 1234](README.md#record-618280a82eba41dca077b0ec00406e72)<br>2026-11-15T21:26:40.877657+00:00（記録時刻）<br>[親 &#35;1990](../README.md) / 親の直接活動 | [結果 1232](README.md#record-a8af22db8df64f829a3302122e3c3d9e)、[結果 1233](README.md#record-2c65f2a069ff4b79b1f741456b37de1b) | 記録不足・判断: parent decision not recorded for this operation | merge&#95;gate.merge: ended<br>merge / 終了（成果受入とは別） | [記録本文](event-618280a82eba41dca077b0ec00406e72.json)<br>前の記録: [行動 1231](README.md#record-fa9ca82e343f4322bbeb3f5949c78601)、[結果 1232](README.md#record-a8af22db8df64f829a3302122e3c3d9e)、[結果 1233](README.md#record-2c65f2a069ff4b79b1f741456b37de1b) |

<details><summary>反映した記録と補助情報</summary>

- [結果 1232](README.md#record-a8af22db8df64f829a3302122e3c3d9e)<br>時刻: 発生時刻: 未取得: source occurrence time unavailable / 受信時刻: 観測: 2026-11-15T21:26:40.023267+00:00 / 記録時刻: 2026-11-15T21:26:40.023281+00:00<br>補助情報（欠測と累積値を保持、加算なし）: 実効モデル: 未取得: not reported by this source / 実行秒数: 未取得: not reported by this source / 選択モデル: 未取得: not reported by this source / 使用量: 未取得: not reported by this source / 待機秒数: 未取得: not reported by this source
- [結果 1233](README.md#record-2c65f2a069ff4b79b1f741456b37de1b)<br>時刻: 発生時刻: 未取得: source occurrence time unavailable / 受信時刻: 観測: 2026-11-15T21:26:40.454033+00:00 / 記録時刻: 2026-11-15T21:26:40.454048+00:00<br>補助情報（欠測と累積値を保持、加算なし）: 実効モデル: 未取得: not reported by this source / 実行秒数: 未取得: not reported by this source / 選択モデル: 未取得: not reported by this source / 使用量: 未取得: not reported by this source / 待機秒数: 未取得: not reported by this source

</details>

