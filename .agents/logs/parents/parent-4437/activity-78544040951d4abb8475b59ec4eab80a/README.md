# parent.review-request・review.run / 親 &#35;4437 の直接活動 / https://github.com/Motoki0705/tennis-lab/issues/4437, https://github.com/Motoki0705/tennis-lab/pull/

結果 → 親の判断と理由 → 実際の行動 → 次の結果を、参照で辿る表示です。

反映範囲: このHEADの記録集合 35 件。記録時刻 2026-12-12T17:19:08.006063+00:00 〜 2026-12-12T19:00:58.908380+00:00。

公開待ち: このHEADのmain反映と、まだGitに無い非公開記録は `decision-log-status` で照合してください。ここでは未公開件数や最新状態を推測しません。

[上の階層](../README.md) · [親一覧](../../README.md)

35 記録 / 判断 1 件。失敗・拒否の結果: 6 件。未判断の結果: 13 件。親の確認未記録: 13 件。判断済み未実行の計画: 0 件。記録不足の最終報告: 0 件（結果イベント単位）。最終報告の観測対象外: 12 件（結果イベント単位）。

## 最近の親判断

判断 1 件。直近1件を表示。過去の判断は各活動の詳細へ。

| 時刻・対象 | 結果 | 親の判断と理由 | 次の行動・実行状態 | 根拠 |
| --- | --- | --- | --- | --- |
| [判断 411](../activity-78544040951d4abb8475b59ec4eab80a-records-0001/README.md#record-6b1f67f550ff4296af3764b3c25a919e)<br>2026-12-12T17:19:08.006063+00:00（記録時刻）<br>[親 &#35;4437](../README.md) / 親の直接活動 | 入力: 初回要求・合意（根拠参照） | continue: &#35;4445 の受入条件ごとに、ワーカー報告・PR本文・E: 上の実データを親が照合した。正式レビューに渡す。<br><br>- 条件1（形式と禁止項目）: E: の &#96;data/ball&#95;detection/&#123;web,tracknet,meiji&#125;&#91;local path&#93;&#96; に &#96;clips.jsonl&#96;・&#96;splits.json&#96;・&#96;hashes.json&#96;・&#96;shards/&#96;・出自別の注釈がある。親が3つの &#96;clips.jsonl&#96; のキーを列挙し、版名・schemaの版・&#96;target&#95;semantics&#96;・教師mask・重みのキーがないことを確認した。Webの注釈にあるframeごとの &#96;is&#95;target&#96; は、&#35;4439 の設計どおり「注釈依頼の対象範囲」という事実で、教師の採点可否ではない。<br>- 条件3（全frameの照合）: ワーカーは 1,800 clip・1,065,949 frame で差分0を報告した。親も旧store &#96;ball-mix-v2-existing500-720p-20261018&#96; と新しいWeb datasetを、無作為に選んだ10 clip（frame計約6,000）で独立に照合した。frame数・PTS・注釈範囲・画像のbyte位置・点の座標（&#96;null&#96; の位置も含む）・split が全件一致し、画像シャードのinode共有も確認した。<br>- 条件4（元注釈）・条件5（4cam）・条件6（digest）・条件7（容量）: PR本文に件数・ハッシュ一致・登録の記録がある（Web 1,534/1,534、TrackNet 95/95、Meiji 3cam 171/171。4cam 184,912 frame、範囲外の座標4,144件・画面外の申告487件。6,432ファイルのSHA-256一致。追加の容量は27.05 GBで、うち26.59 GBが4camのJPEG）。<br>- 条件8（テスト）: 追加19件・push前の規約テスト281件・ruff・mypyが合格。全体CIはPR run 48994302757 とmain run 48995989658 で失敗・エラー217件が一致し、PR固有の失敗は0件。親もJUnitを取得して独立に照合し、11シャードで失敗・エラーのnode IDと区分の集合が一致（JUnit上216件、片側だけ0件）することを確認した。 | parent.review-request（レビュー / 要求済み・実行未確認） [行動 412](../activity-78544040951d4abb8475b59ec4eab80a-records-0001/README.md#record-920496b81d9841f29c09dd4454b9ed02)<br>実行の結果: [結果 413](../activity-78544040951d4abb8475b59ec4eab80a-records-0001/README.md#record-c7d4f75887c0489da3940c2568f4c18a) success / machine: parent.review-request: PRs=4537 / PR &#35;4537 / HEAD da7d20ae5b093baf3997e7a7beed48ad4ccbaaed、[結果 414](../activity-78544040951d4abb8475b59ec4eab80a-records-0001/README.md#record-12d37e8d9a374fb59b88774046e3ce64) unknown / machine: parent.review-request: unknown | [記録本文](event-6b1f67f550ff4296af3764b3c25a919e.json)<br>[根拠](https://github.com/Motoki0705/tennis-lab/issues/4437)（内容識別あり・全文復元は未保証）<br>根拠非公開・記録不足: capture&#95;source=parent.review-request; artifact=operation judgement; content&#95;sha256=580bcc2018c93e60188eb27fe2b45c074d7362a3dff78591f9b77800406e2f89; private evidence<br>次の記録: [行動 412](../activity-78544040951d4abb8475b59ec4eab80a-records-0001/README.md#record-920496b81d9841f29c09dd4454b9ed02) |

直近の観測（受入の判定とは別）: [結果 667](../activity-78544040951d4abb8475b59ec4eab80a-records-0003/README.md#record-81c7f2c70c3941aea95f4984a1ec2a32) partial / machine: Automatic progression: parent&#95;wait / blocker&#95;repair&#95;failed: PR HEAD changed while blocker verification was waiting<br>[行動 666](../activity-78544040951d4abb8475b59ec4eab80a-records-0003/README.md#record-143e63e9d25347f898a4c687b1fbe06f) merge / 実行中

## 全記録の詳細

[全35記録（3ページ）](../activity-78544040951d4abb8475b59ec4eab80a-records-0001/README.md)

