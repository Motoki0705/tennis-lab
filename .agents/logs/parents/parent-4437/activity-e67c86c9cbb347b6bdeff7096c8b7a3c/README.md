# parent.review-request・review.run / 親 &#35;4437 の直接活動 / https://github.com/Motoki0705/tennis-lab/issues/4437, https://github.com/Motoki0705/tennis-lab/pull/

結果 → 親の判断と理由 → 実際の行動 → 次の結果を、参照で辿る表示です。

反映範囲: このHEADの記録集合 19 件。記録時刻 2026-12-12T16:43:52.279983+00:00 〜 2026-12-12T17:16:25.806754+00:00。

公開待ち: このHEADのmain反映と、まだGitに無い非公開記録は `decision-log-status` で照合してください。ここでは未公開件数や最新状態を推測しません。

[上の階層](../README.md) · [親一覧](../../README.md)

19 記録 / 判断 1 件。失敗・拒否の結果: 0 件。未判断の結果: 8 件。親の確認未記録: 8 件。判断済み未実行の計画: 0 件。記録不足の最終報告: 0 件（結果イベント単位）。最終報告の観測対象外: 7 件（結果イベント単位）。

## 最近の親判断

判断 1 件。直近1件を表示。過去の判断は各活動の詳細へ。

| 時刻・対象 | 結果 | 親の判断と理由 | 次の行動・実行状態 | 根拠 |
| --- | --- | --- | --- | --- |
| [判断 264](../activity-e67c86c9cbb347b6bdeff7096c8b7a3c-records-0001/README.md#record-15bb3a8d4a8f4a9687b50b315c9607e8)<br>2026-12-12T16:43:52.279983+00:00（記録時刻）<br>[親 &#35;4437](../README.md) / 親の直接活動 | 入力: 初回要求・合意（根拠参照） | continue: &#35;4501 の受入条件ごとに、ワーカー報告・PR本文・差分を親が照合した。正式レビューに渡す。<br><br>- 条件1（人間が選んだモデル変種の削除）・条件3（固定長query・hybridのモデル・推論・checkpoint形式・旧予測案の削除）: PR本文の &#96;rg&#96; の条件と結果を確認した。親もPR HEAD &#96;a6f9c4829&#96; で &#96;git grep&#96; を実行し、主要なクラス名・schema名・config名に該当がないことを確認した。&#96;configs/model/&#96; は学習に使う4構成（conv&#95;next&#95;unet、mdd&#95;dpt&#95;heatmap、mdd&#95;temporal&#95;query、mdd&#95;mhc&#95;query）だけになった。<br>- 条件2（事前推論のConvNeXt化）: 注釈の &#96;annotation/inference.py&#96; は、sceneの &#96;ball&#95;detection.py&#96; と同じ &#96;BgrToTensorTransform&#96;・&#96;iter&#95;temporal&#95;windows&#96;・&#96;BallDetectionPredictor&#96;・&#96;denormalize&#95;grid&#95;keypoints&#96; を使う。既定値は &#96;pin&#95;scene&#95;defaults&#96; で &#96;src/tennis&#95;scene/configs/pipeline.yaml&#96; から読む。小型ConvNeXtとJPEGで保存・再開・レビューを、&#35;935の実重みでCPU推論を確認した記録がある。実際のcampaignは2026-12-12の人間の判断で実行しない。<br>- 条件4（残す経路とsceneのボール検出）: Hydra合成4構成が基準版と一致し、DPT・query・ConvNeXtのCPU 1更新と、sceneの &#96;test&#95;ball&#95;detection.py&#96; 31件の合格が記録されている。<br>- 条件5（テストとCI）: ruff・mypy・push前の規約テスト373件が合格している。全体CIは、2秒差で起動したPR run 48995986749 とmain run 48995989658 で失敗・エラー217件が全件一致し、PR固有の失敗は0件。親もJUnitを取得して独立に照合し、失敗・エラーのnode IDと区分の集合が一致（JUnit上216件、片側だけ0件）することを確認した。 | parent.review-request（レビュー / 要求済み・実行未確認） [行動 265](../activity-e67c86c9cbb347b6bdeff7096c8b7a3c-records-0001/README.md#record-6e6b0022d7ac46b49903bab8f6948fae)<br>実行の結果: [結果 266](../activity-e67c86c9cbb347b6bdeff7096c8b7a3c-records-0001/README.md#record-ff9e9227ac734e99933eca65bf608aa4) success / machine: parent.review-request: PRs=4546 / PR &#35;4546 / HEAD a6f9c482921921bbc69572f9f61202531db26d33、[結果 267](../activity-e67c86c9cbb347b6bdeff7096c8b7a3c-records-0001/README.md#record-a961fe4a6cd24c099dce0d20a19d3d5d) unknown / machine: parent.review-request: unknown | [記録本文](event-15bb3a8d4a8f4a9687b50b315c9607e8.json)<br>[根拠](https://github.com/Motoki0705/tennis-lab/issues/4437)（内容識別あり・全文復元は未保証）<br>根拠非公開・記録不足: capture&#95;source=parent.review-request; artifact=operation judgement; content&#95;sha256=89c559b247902530f834f1d2abd0e885a1e30810315cf08c5aae6d8642dd94b1; private evidence<br>次の記録: [行動 265](../activity-e67c86c9cbb347b6bdeff7096c8b7a3c-records-0001/README.md#record-6e6b0022d7ac46b49903bab8f6948fae) |

直近の観測（受入の判定とは別）: [結果 296](../activity-e67c86c9cbb347b6bdeff7096c8b7a3c-records-0002/README.md#record-cf1fb3131dc84e15ae0c7eaf03830624) success / machine: Automatic progression: completed / None<br>[行動 297](../activity-e67c86c9cbb347b6bdeff7096c8b7a3c-records-0002/README.md#record-20682fd353fc4655aa44f742e4c64162) merge / 終了（成果受入とは別）

## 全記録の詳細

[全19記録（2ページ）](../activity-e67c86c9cbb347b6bdeff7096c8b7a3c-records-0001/README.md)

