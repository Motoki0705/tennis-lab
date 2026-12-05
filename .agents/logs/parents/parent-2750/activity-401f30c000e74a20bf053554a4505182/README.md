# parent.run-worker / 担当issue &#35;3445

結果 → 親の判断と理由 → 実際の行動 → 次の結果を、参照で辿る表示です。

反映範囲: このHEADの記録集合 3 件。記録時刻 2026-12-03T15:20:24.007473+00:00 〜 2026-12-03T15:20:25.229374+00:00。

公開待ち: このHEADのmain反映と、まだGitに無い非公開記録は `decision-log-status` で照合してください。ここでは未公開件数や最新状態を推測しません。

[上の階層](../README.md) · [親一覧](../../README.md)

3 記録 / 判断 0 件。失敗・拒否の結果: 1 件。未判断の結果: 1 件。親の確認未記録: 1 件。判断済み未実行の計画: 0 件。記録不足の最終報告: 0 件（結果イベント単位）。最終報告の観測対象外: 1 件（結果イベント単位）。

直近の観測（受入の判定とは別）: [結果 14064](README.md#record-255cd9ecd30243379de2a484eeb5d439) rejected / machine: parent.run-worker: rejected before execution / FileNotFoundError / details in private evidence<br>[行動 14065](README.md#record-cbe4e8d2a53f44238e4b35022e9dea25) 新しいAIの起動 / 起動前拒否

## 全記録の詳細

| 時刻・対象 | 結果 | 親の判断と理由 | 次の行動・実行状態 | 根拠 |
| --- | --- | --- | --- | --- |
| <a id="record-e48db40a1cf940d6926170962fb3e771"></a>[行動 14063](README.md#record-e48db40a1cf940d6926170962fb3e771)<br>2026-12-03T15:20:24.007473+00:00（記録時刻）<br>[親 &#35;2750](../README.md) / [担当 &#35;3445](../child-3445/README.md) | [結果 14064](README.md#record-255cd9ecd30243379de2a484eeb5d439) | 記録不足・判断: parent decision not recorded for this operation | parent.run-worker: requested<br>新しいAIの起動 / 要求済み・実行未確認 | [記録本文](event-e48db40a1cf940d6926170962fb3e771.json)<br>次の記録: [結果 14064](README.md#record-255cd9ecd30243379de2a484eeb5d439)、[行動 14065](README.md#record-cbe4e8d2a53f44238e4b35022e9dea25) |
| <a id="record-255cd9ecd30243379de2a484eeb5d439"></a>[結果 14064](README.md#record-255cd9ecd30243379de2a484eeb5d439)<br>2026-12-03T15:20:24.656406+00:00（記録時刻）<br>[親 &#35;2750](../README.md) / [担当 &#35;3445](../child-3445/README.md) | parent.run-worker: rejected before execution<br>FileNotFoundError<br>details in private evidence<br>rejected / machine<br>親の確認未記録<br>最終報告の観測対象外（記録された理由による）<br>前回との差: コード: 未確認 / 実行条件: 未確認 / 指示: 未確認 / 要件: 未確認 / 確認済み範囲: 未確認 | 未判断 | 判断待ち | [記録本文](event-255cd9ecd30243379de2a484eeb5d439.json)<br>根拠非公開・記録不足: capture&#95;source=parent.run-worker; artifact=command response; content&#95;sha256=bb0cc799567a63b85eb77beb18be6faa212ef7f5d57680f0df97d5ea809ca8fa; private evidence<br>前の記録: [行動 14063](README.md#record-e48db40a1cf940d6926170962fb3e771)<br>次の記録: [行動 14065](README.md#record-cbe4e8d2a53f44238e4b35022e9dea25) |
| <a id="record-cbe4e8d2a53f44238e4b35022e9dea25"></a>[行動 14065](README.md#record-cbe4e8d2a53f44238e4b35022e9dea25)<br>2026-12-03T15:20:25.229374+00:00（記録時刻）<br>[親 &#35;2750](../README.md) / [担当 &#35;3445](../child-3445/README.md) | [結果 14064](README.md#record-255cd9ecd30243379de2a484eeb5d439) | 記録不足・判断: parent decision not recorded for this operation | parent.run-worker: rejected&#95;before&#95;start<br>新しいAIの起動 / 起動前拒否 | [記録本文](event-cbe4e8d2a53f44238e4b35022e9dea25.json)<br>前の記録: [行動 14063](README.md#record-e48db40a1cf940d6926170962fb3e771)、[結果 14064](README.md#record-255cd9ecd30243379de2a484eeb5d439) |

<details><summary>反映した記録と補助情報</summary>

- [結果 14064](README.md#record-255cd9ecd30243379de2a484eeb5d439)<br>時刻: 発生時刻: 未取得: source occurrence time unavailable / 受信時刻: 観測: 2026-12-03T15:20:24.656388+00:00 / 記録時刻: 2026-12-03T15:20:24.656406+00:00<br>補助情報（欠測と累積値を保持、加算なし）: 実効モデル: 未取得: not reported by this source / 実行秒数: 未取得: not reported by this source / 選択モデル: 未取得: not reported by this source / 使用量: 未取得: not reported by this source / 待機秒数: 未取得: not reported by this source

</details>

