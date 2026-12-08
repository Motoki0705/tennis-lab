# parent.decide / 親 &#35;2707 の直接活動

結果 → 親の判断と理由 → 実際の行動 → 次の結果を、参照で辿る表示です。

反映範囲: このHEADの記録集合 4 件。記録時刻 2026-12-01T17:04:49.624318+00:00 〜 2026-12-01T17:04:49.747484+00:00。

公開待ち: このHEADのmain反映と、まだGitに無い非公開記録は `decision-log-status` で照合してください。ここでは未公開件数や最新状態を推測しません。

[上の階層](../README.md) · [親一覧](../../README.md)

4 記録 / 判断 1 件。失敗・拒否の結果: 0 件。未判断の結果: 1 件。親の確認未記録: 1 件。判断済み未実行の計画: 0 件。記録不足の最終報告: 0 件（結果イベント単位）。最終報告の観測対象外: 1 件（結果イベント単位）。

## 最近の親判断

判断 1 件。直近1件を表示。過去の判断は各活動の詳細へ。

| 時刻・対象 | 結果 | 親の判断と理由 | 次の行動・実行状態 | 根拠 |
| --- | --- | --- | --- | --- |
| [判断 26](README.md#record-5f3d845b62f4462cbda7d1cee9764733)<br>2026-12-01T17:04:49.624318+00:00（記録時刻）<br>[親 &#35;2707](../README.md) / 親の直接活動 | 入力: [結果 19](../activity-1a60cb5a83c848e19dbe4fafa923586d/README.md#record-04a936faa1b74e86ad77195cf5e2cd23) success / machine: runner.result: completed / turn&#95;end&#95;reason: completed / 終了値: 0<br>[結果 12](../activity-222b55f96b17457e9e5fa5aef64a7234/README.md#record-e6149586ecc64405a7c87782a5ce8bcd) success / machine: runner.result: completed / turn&#95;end&#95;reason: completed / 終了値: 0 | continue: 調査2件を受けて、合意の範囲内で次の分析方針を事前に固定する。&#40;1&#41; 採点フレームは元動画の2フレームおき（約30Hz）で、採点外フレームは参照が無いため、時間方向の指標は採点点列で定義する。元フレーム単位で両端を確認できる欠測runと、物理的な再出現遅延はN/Aとして報告する。Issue本文の『採点対象の連続した観測可能区間で測る』に一致する。&#40;2&#41; 主条件は全元フレームを入力する stride 1（59.94fps）とする。学習時のSportsMOTは25fpsで、track寿命30フレームは秒に直すと半分以下になる。そこで、採点フレームと一致する stride 2（29.97fps）の入力を PT16 の副条件として事前に追加する。主比較とは混同しない。&#40;3&#41; TAQ-MOTR Mix は、固定commitに同梱され、重みと全854キーが strict 一致する sportsmot&#95;train の設定で測る。Mix専用の設定ファイルは公開されていないことを明記する。&#40;4&#41; MOTR系の『native検出出力』は、track の採否・ID閾値・補間より前の decoder 出力の全有効query（検出queryと追跡queryの両方）の人物scoreとBBoxとする。検出queryだけの出力は、新規発見の診断として別に出す。最終track出力（ID付き）は別条件で採点する。&#40;5&#41; 優位・同等・劣後の判定は予測を見る前に固定する。clip×camera×選手を単位とするクラスタbootstrap（10,000回）で、単フレームの最良条件とのRecall差の95%CIを出す。下限が0より上なら優位、上限が0より下なら劣後、CIが±1.0ポイントの内側に収まれば同等、どれにも当たらなければ判定保留とする。Recall@0.50・Recall@0.75・小人物Recall@0.50・難例層ごとに同じ規則を使う。&#40;6&#41; 動きの大きさの層は、参照BBox中心の移動速度（平均BBox高/秒）で分ける。閾値は適格26,153組のP50とP90（0.296と1.179）に予測を見る前に固定する。交差の候補は、primary の調査にある定義（疑似BBox同士のIoU&gt;0.10が続き、中心xの左右順が反転する区間）で固定する。 | 次の行動なし（判断の記録どおり） | [記録本文](event-5f3d845b62f4462cbda7d1cee9764733.json)<br>根拠非公開・記録不足: capture&#95;source=parent.decide; artifact=decision spec; content&#95;sha256=64ce067d2a4dd37ff9cad5438991048b105275d08c61c7c08280bdd22f170949; private evidence<br>前の記録: [結果 19](../activity-1a60cb5a83c848e19dbe4fafa923586d/README.md#record-04a936faa1b74e86ad77195cf5e2cd23)、[結果 12](../activity-222b55f96b17457e9e5fa5aef64a7234/README.md#record-e6149586ecc64405a7c87782a5ce8bcd) |

直近の観測（受入の判定とは別）: [結果 28](README.md#record-7a6f1bf9f15740dba258d072d98f71f4) success / machine: parent.decide: explicit decision recorded<br>[行動 29](README.md#record-45ef28f427cc477888eab21ad9302c34) 記録 / 終了（成果受入とは別）

## 全記録の詳細

| 時刻・対象 | 結果 | 親の判断と理由 | 次の行動・実行状態 | 根拠 |
| --- | --- | --- | --- | --- |
| <a id="record-5f3d845b62f4462cbda7d1cee9764733"></a>[判断 26](README.md#record-5f3d845b62f4462cbda7d1cee9764733)<br>2026-12-01T17:04:49.624318+00:00（記録時刻）<br>[親 &#35;2707](../README.md) / 親の直接活動 | 入力: [結果 19](../activity-1a60cb5a83c848e19dbe4fafa923586d/README.md#record-04a936faa1b74e86ad77195cf5e2cd23) success / machine: runner.result: completed / turn&#95;end&#95;reason: completed / 終了値: 0<br>[結果 12](../activity-222b55f96b17457e9e5fa5aef64a7234/README.md#record-e6149586ecc64405a7c87782a5ce8bcd) success / machine: runner.result: completed / turn&#95;end&#95;reason: completed / 終了値: 0 | continue: 調査2件を受けて、合意の範囲内で次の分析方針を事前に固定する。&#40;1&#41; 採点フレームは元動画の2フレームおき（約30Hz）で、採点外フレームは参照が無いため、時間方向の指標は採点点列で定義する。元フレーム単位で両端を確認できる欠測runと、物理的な再出現遅延はN/Aとして報告する。Issue本文の『採点対象の連続した観測可能区間で測る』に一致する。&#40;2&#41; 主条件は全元フレームを入力する stride 1（59.94fps）とする。学習時のSportsMOTは25fpsで、track寿命30フレームは秒に直すと半分以下になる。そこで、採点フレームと一致する stride 2（29.97fps）の入力を PT16 の副条件として事前に追加する。主比較とは混同しない。&#40;3&#41; TAQ-MOTR Mix は、固定commitに同梱され、重みと全854キーが strict 一致する sportsmot&#95;train の設定で測る。Mix専用の設定ファイルは公開されていないことを明記する。&#40;4&#41; MOTR系の『native検出出力』は、track の採否・ID閾値・補間より前の decoder 出力の全有効query（検出queryと追跡queryの両方）の人物scoreとBBoxとする。検出queryだけの出力は、新規発見の診断として別に出す。最終track出力（ID付き）は別条件で採点する。&#40;5&#41; 優位・同等・劣後の判定は予測を見る前に固定する。clip×camera×選手を単位とするクラスタbootstrap（10,000回）で、単フレームの最良条件とのRecall差の95%CIを出す。下限が0より上なら優位、上限が0より下なら劣後、CIが±1.0ポイントの内側に収まれば同等、どれにも当たらなければ判定保留とする。Recall@0.50・Recall@0.75・小人物Recall@0.50・難例層ごとに同じ規則を使う。&#40;6&#41; 動きの大きさの層は、参照BBox中心の移動速度（平均BBox高/秒）で分ける。閾値は適格26,153組のP50とP90（0.296と1.179）に予測を見る前に固定する。交差の候補は、primary の調査にある定義（疑似BBox同士のIoU&gt;0.10が続き、中心xの左右順が反転する区間）で固定する。 | 次の行動なし（判断の記録どおり） | [記録本文](event-5f3d845b62f4462cbda7d1cee9764733.json)<br>根拠非公開・記録不足: capture&#95;source=parent.decide; artifact=decision spec; content&#95;sha256=64ce067d2a4dd37ff9cad5438991048b105275d08c61c7c08280bdd22f170949; private evidence<br>前の記録: [結果 19](../activity-1a60cb5a83c848e19dbe4fafa923586d/README.md#record-04a936faa1b74e86ad77195cf5e2cd23)、[結果 12](../activity-222b55f96b17457e9e5fa5aef64a7234/README.md#record-e6149586ecc64405a7c87782a5ce8bcd) |
| <a id="record-1e71878dfb3b41668ac26de40679fedb"></a>[行動 27](README.md#record-1e71878dfb3b41668ac26de40679fedb)<br>2026-12-01T17:04:49.632038+00:00（記録時刻）<br>[親 &#35;2707](../README.md) / 親の直接活動 | [結果 28](README.md#record-7a6f1bf9f15740dba258d072d98f71f4) | 記録不足・判断: parent decision not recorded for this operation | parent.decide: requested<br>記録 / 要求済み・実行未確認 | [記録本文](event-1e71878dfb3b41668ac26de40679fedb.json)<br>次の記録: [結果 28](README.md#record-7a6f1bf9f15740dba258d072d98f71f4)、[行動 29](README.md#record-45ef28f427cc477888eab21ad9302c34) |
| <a id="record-7a6f1bf9f15740dba258d072d98f71f4"></a>[結果 28](README.md#record-7a6f1bf9f15740dba258d072d98f71f4)<br>2026-12-01T17:04:49.712609+00:00（記録時刻）<br>[親 &#35;2707](../README.md) / 親の直接活動 | parent.decide: explicit decision recorded<br>success / machine<br>親の確認未記録<br>最終報告の観測対象外（記録された理由による）<br>前回との差: コード: 未確認 / 実行条件: 未確認 / 指示: 未確認 / 要件: 未確認 / 確認済み範囲: 未確認 | 未判断 | 判断待ち | [記録本文](event-7a6f1bf9f15740dba258d072d98f71f4.json)<br>根拠非公開・記録不足: capture&#95;source=parent.decide; artifact=command response; content&#95;sha256=a9126b3140cdd71f2a915de0acdea00bc5f27db70aa667002180ce9060f19006; private evidence<br>前の記録: [行動 27](README.md#record-1e71878dfb3b41668ac26de40679fedb)<br>次の記録: [行動 29](README.md#record-45ef28f427cc477888eab21ad9302c34) |
| <a id="record-45ef28f427cc477888eab21ad9302c34"></a>[行動 29](README.md#record-45ef28f427cc477888eab21ad9302c34)<br>2026-12-01T17:04:49.747484+00:00（記録時刻）<br>[親 &#35;2707](../README.md) / 親の直接活動 | [結果 28](README.md#record-7a6f1bf9f15740dba258d072d98f71f4) | 記録不足・判断: parent decision not recorded for this operation | parent.decide: ended<br>記録 / 終了（成果受入とは別） | [記録本文](event-45ef28f427cc477888eab21ad9302c34.json)<br>前の記録: [行動 27](README.md#record-1e71878dfb3b41668ac26de40679fedb)、[結果 28](README.md#record-7a6f1bf9f15740dba258d072d98f71f4) |

<details><summary>反映した記録と補助情報</summary>

- [結果 28](README.md#record-7a6f1bf9f15740dba258d072d98f71f4)<br>時刻: 発生時刻: 未取得: source occurrence time unavailable / 受信時刻: 観測: 2026-12-01T17:04:49.712592+00:00 / 記録時刻: 2026-12-01T17:04:49.712609+00:00<br>補助情報（欠測と累積値を保持、加算なし）: 実効モデル: 未取得: not reported by this source / 実行秒数: 未取得: not reported by this source / 選択モデル: 未取得: not reported by this source / 使用量: 未取得: not reported by this source / 待機秒数: 未取得: not reported by this source

</details>

