# parent.merge-continue / 親 &#35;3714 の直接活動 / https://github.com/Motoki0705/tennis-lab/issues/3714, https://github.com/Motoki0705/tennis-lab/pull/

結果 → 親の判断と理由 → 実際の行動 → 次の結果を、参照で辿る表示です。

反映範囲: このHEADの記録集合 5 件。記録時刻 2026-12-07T21:08:51.557808+00:00 〜 2026-12-07T21:09:03.243163+00:00。

公開待ち: このHEADのmain反映と、まだGitに無い非公開記録は `decision-log-status` で照合してください。ここでは未公開件数や最新状態を推測しません。

[上の階層](../README.md) · [親一覧](../../README.md)

5 記録 / 判断 1 件。失敗・拒否の結果: 0 件。未判断の結果: 1 件。親の確認未記録: 1 件。判断済み未実行の計画: 0 件。記録不足の最終報告: 0 件（結果イベント単位）。最終報告の観測対象外: 1 件（結果イベント単位）。

## 最近の親判断

判断 1 件。直近1件を表示。過去の判断は各活動の詳細へ。

| 時刻・対象 | 結果 | 親の判断と理由 | 次の行動・実行状態 | 根拠 |
| --- | --- | --- | --- | --- |
| [判断 939](README.md#record-530089884bfc47688f7c9db3c12ee959)<br>2026-12-07T21:08:51.557808+00:00（記録時刻）<br>[親 &#35;3714](../README.md) / 親の直接活動 | 入力: 初回要求・合意（根拠参照） | adopt: PR &#35;3826 B6 &#40;withdraw&#41; — 親の判断: 重複の全解消と勝者の増分は、この PR の採用条件から外す。B1 の修正（統合の裏付けは2視点以上の直接観測に限る）を優先する。clip&#95;008 の403・416と clip&#95;021 の422・428は、片方の候補の直接観測が1視点しかなく、推定座標を裏付けに使わない限り統合できない。探索幅を広げても同じ。推定座標で候補を消すのは静かなフォールバックにあたるので行わない。親が head b22a8f9a で train・val を再計測し、既決31点（train 25、val 6）の勝者と終了原因の維持、全種類・全段の再現率の維持、物理バウンドの certain の一致（train 66/66、val 15/15）を確認した。子 issue &#35;3806 の受入条件のうち「同じ接触の重複をなくす」「Auto で勝者が決まる点が増える」は未達として、理由（規則による検出器と直接観測の不足が上限）を issue と記録 PR &#35;3823 に残す。採用範囲は、バウンドの確度付け、直接観測で裏付けられる重複の統合、当てはめ不成立の理由の保全、producer の混在の拒否とする。 | parent.merge-continue（再開 / 終了（成果受入とは別）） [行動 940](README.md#record-31efe393c090446fb88907b8e9903a39) → [行動 941](README.md#record-fc3092df894a402da0f421b61b7ee426) → [行動 943](README.md#record-96f8c425079345b29e598dab07719348)<br>実行の結果: [結果 942](README.md#record-f61b1e936c044598ac361b02cdf80ec2) success / machine: parent.merge-continue: success / 対象PR: 3826 | [記録本文](event-530089884bfc47688f7c9db3c12ee959.json)<br>[根拠](https://github.com/Motoki0705/tennis-lab/issues/3714)（内容識別あり・全文復元は未保証）<br>根拠非公開・記録不足: capture&#95;source=parent.merge-continue; artifact=operation judgement; content&#95;sha256=e7ef922c0b6226b2ab9204bbc1561e40cb32b8ed804e036ddc44281a0bb775ac; private evidence<br>次の記録: [行動 940](README.md#record-31efe393c090446fb88907b8e9903a39)、[行動 941](README.md#record-fc3092df894a402da0f421b61b7ee426)、[行動 943](README.md#record-96f8c425079345b29e598dab07719348) |

直近の観測（受入の判定とは別）: [結果 942](README.md#record-f61b1e936c044598ac361b02cdf80ec2) success / machine: parent.merge-continue: success / 対象PR: 3826<br>[行動 943](README.md#record-96f8c425079345b29e598dab07719348) 再開 / 終了（成果受入とは別）

## 全記録の詳細

| 時刻・対象 | 結果 | 親の判断と理由 | 次の行動・実行状態 | 根拠 |
| --- | --- | --- | --- | --- |
| <a id="record-530089884bfc47688f7c9db3c12ee959"></a>[判断 939](README.md#record-530089884bfc47688f7c9db3c12ee959)<br>2026-12-07T21:08:51.557808+00:00（記録時刻）<br>[親 &#35;3714](../README.md) / 親の直接活動 | 入力: 初回要求・合意（根拠参照） | adopt: PR &#35;3826 B6 &#40;withdraw&#41; — 親の判断: 重複の全解消と勝者の増分は、この PR の採用条件から外す。B1 の修正（統合の裏付けは2視点以上の直接観測に限る）を優先する。clip&#95;008 の403・416と clip&#95;021 の422・428は、片方の候補の直接観測が1視点しかなく、推定座標を裏付けに使わない限り統合できない。探索幅を広げても同じ。推定座標で候補を消すのは静かなフォールバックにあたるので行わない。親が head b22a8f9a で train・val を再計測し、既決31点（train 25、val 6）の勝者と終了原因の維持、全種類・全段の再現率の維持、物理バウンドの certain の一致（train 66/66、val 15/15）を確認した。子 issue &#35;3806 の受入条件のうち「同じ接触の重複をなくす」「Auto で勝者が決まる点が増える」は未達として、理由（規則による検出器と直接観測の不足が上限）を issue と記録 PR &#35;3823 に残す。採用範囲は、バウンドの確度付け、直接観測で裏付けられる重複の統合、当てはめ不成立の理由の保全、producer の混在の拒否とする。 | parent.merge-continue（再開 / 終了（成果受入とは別）） [行動 940](README.md#record-31efe393c090446fb88907b8e9903a39) → [行動 941](README.md#record-fc3092df894a402da0f421b61b7ee426) → [行動 943](README.md#record-96f8c425079345b29e598dab07719348)<br>実行の結果: [結果 942](README.md#record-f61b1e936c044598ac361b02cdf80ec2) success / machine: parent.merge-continue: success / 対象PR: 3826 | [記録本文](event-530089884bfc47688f7c9db3c12ee959.json)<br>[根拠](https://github.com/Motoki0705/tennis-lab/issues/3714)（内容識別あり・全文復元は未保証）<br>根拠非公開・記録不足: capture&#95;source=parent.merge-continue; artifact=operation judgement; content&#95;sha256=e7ef922c0b6226b2ab9204bbc1561e40cb32b8ed804e036ddc44281a0bb775ac; private evidence<br>次の記録: [行動 940](README.md#record-31efe393c090446fb88907b8e9903a39)、[行動 941](README.md#record-fc3092df894a402da0f421b61b7ee426)、[行動 943](README.md#record-96f8c425079345b29e598dab07719348) |
| <a id="record-31efe393c090446fb88907b8e9903a39"></a>[行動 940](README.md#record-31efe393c090446fb88907b8e9903a39)<br>2026-12-07T21:08:51.930840+00:00（記録時刻）<br>[親 &#35;3714](../README.md) / 親の直接活動 | 結果記録なし | [判断 939](README.md#record-530089884bfc47688f7c9db3c12ee959) | parent.merge-continue: requested<br>再開 / 要求済み・実行未確認 | [記録本文](event-31efe393c090446fb88907b8e9903a39.json)<br>前の記録: [判断 939](README.md#record-530089884bfc47688f7c9db3c12ee959)<br>次の記録: [行動 941](README.md#record-fc3092df894a402da0f421b61b7ee426) |
| <a id="record-fc3092df894a402da0f421b61b7ee426"></a>[行動 941](README.md#record-fc3092df894a402da0f421b61b7ee426)<br>2026-12-07T21:08:52.327747+00:00（記録時刻）<br>[親 &#35;3714](../README.md) / 親の直接活動 | [結果 942](README.md#record-f61b1e936c044598ac361b02cdf80ec2) | [判断 939](README.md#record-530089884bfc47688f7c9db3c12ee959) | parent handler entered; no AI launch implied<br>再開 / 実行中 | [記録本文](event-fc3092df894a402da0f421b61b7ee426.json)<br>前の記録: [判断 939](README.md#record-530089884bfc47688f7c9db3c12ee959)、[行動 940](README.md#record-31efe393c090446fb88907b8e9903a39)<br>次の記録: [結果 942](README.md#record-f61b1e936c044598ac361b02cdf80ec2)、[行動 943](README.md#record-96f8c425079345b29e598dab07719348) |
| <a id="record-f61b1e936c044598ac361b02cdf80ec2"></a>[結果 942](README.md#record-f61b1e936c044598ac361b02cdf80ec2)<br>2026-12-07T21:09:02.856379+00:00（記録時刻）<br>[親 &#35;3714](../README.md) / 親の直接活動 | parent.merge-continue: success<br>対象PR: 3826<br>success / machine<br>親の確認未記録<br>最終報告の観測対象外（記録された理由による）<br>前回との差: コード: 未確認 / 実行条件: 未確認 / 指示: 未確認 / 要件: 未確認 / 確認済み範囲: 未確認 | 未判断 | 判断待ち | [記録本文](event-f61b1e936c044598ac361b02cdf80ec2.json)<br>根拠非公開・記録不足: capture&#95;source=parent.merge-continue; artifact=command response; content&#95;sha256=7ca57cf7dbc2fc2d8375dc780119a8c3a28f8e76c963abc8f2f5e819eb1a47af; private evidence<br>前の記録: [行動 941](README.md#record-fc3092df894a402da0f421b61b7ee426)<br>次の記録: [行動 943](README.md#record-96f8c425079345b29e598dab07719348) |
| <a id="record-96f8c425079345b29e598dab07719348"></a>[行動 943](README.md#record-96f8c425079345b29e598dab07719348)<br>2026-12-07T21:09:03.243163+00:00（記録時刻）<br>[親 &#35;3714](../README.md) / 親の直接活動 | [結果 942](README.md#record-f61b1e936c044598ac361b02cdf80ec2) | [判断 939](README.md#record-530089884bfc47688f7c9db3c12ee959) | parent.merge-continue: ended<br>再開 / 終了（成果受入とは別） | [記録本文](event-96f8c425079345b29e598dab07719348.json)<br>前の記録: [判断 939](README.md#record-530089884bfc47688f7c9db3c12ee959)、[行動 941](README.md#record-fc3092df894a402da0f421b61b7ee426)、[結果 942](README.md#record-f61b1e936c044598ac361b02cdf80ec2) |

<details><summary>反映した記録と補助情報</summary>

- [結果 942](README.md#record-f61b1e936c044598ac361b02cdf80ec2)<br>時刻: 発生時刻: 未取得: source occurrence time unavailable / 受信時刻: 観測: 2026-12-07T21:09:02.856363+00:00 / 記録時刻: 2026-12-07T21:09:02.856379+00:00<br>補助情報（欠測と累積値を保持、加算なし）: 実効モデル: 未取得: not reported by this source / 実行秒数: 未取得: not reported by this source / 選択モデル: 未取得: not reported by this source / 使用量: 未取得: not reported by this source / 待機秒数: 未取得: not reported by this source

</details>

