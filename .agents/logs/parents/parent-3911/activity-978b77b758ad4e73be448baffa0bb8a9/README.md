# parent.review-request・review.run / 親 &#35;3911 の直接活動 / https://github.com/Motoki0705/tennis-lab/issues/3911, https://github.com/Motoki0705/tennis-lab/pull/

結果 → 親の判断と理由 → 実際の行動 → 次の結果を、参照で辿る表示です。

反映範囲: このHEADの記録集合 19 件。記録時刻 2026-12-10T08:08:36.638737+00:00 〜 2026-12-10T08:27:54.712395+00:00。

公開待ち: このHEADのmain反映と、まだGitに無い非公開記録は `decision-log-status` で照合してください。ここでは未公開件数や最新状態を推測しません。

[上の階層](../README.md) · [親一覧](../../README.md)

19 記録 / 判断 1 件。失敗・拒否の結果: 0 件。未判断の結果: 8 件。親の確認未記録: 8 件。判断済み未実行の計画: 0 件。記録不足の最終報告: 0 件（結果イベント単位）。最終報告の観測対象外: 7 件（結果イベント単位）。

## 最近の親判断

判断 1 件。直近1件を表示。過去の判断は各活動の詳細へ。

| 時刻・対象 | 結果 | 親の判断と理由 | 次の行動・実行状態 | 根拠 |
| --- | --- | --- | --- | --- |
| [判断 548](../activity-978b77b758ad4e73be448baffa0bb8a9-records-0001/README.md#record-e3ffbdfd9d4c46d580797e130fd5b7df)<br>2026-12-10T08:08:36.638737+00:00（記録時刻）<br>[親 &#35;3911](../README.md) / 親の直接活動 | 入力: 初回要求・合意（根拠参照） | continue: &#35;4221 の受入条件5件について、PR本文・差分・証拠ファイル（E: worktree outputs の event&#95;vlm/serving/issue-4221/gpu-check-2/）を担当親が照合した。<br>- 選択画面: split → 種目 → クリップ → イベント（時刻順、時刻・教師ラベル・出所つき）。教師ラベルは隠せる。登録簿の A1 は train・val だけで test は出ない。catalog-report.json で4区分（train ソフト 47/903、train テニス 168/2,446、val ソフト 11/240、val テニス 38/608）が list&#95;samples と全件一致。<br>- 入力の一致: 明治 val video&#95;000/clip&#95;023/oracle&#95;gt/e025 を選択画面と旧フォームで送り、M2 実推論と M4 リプレイの input&#95;sha256（b46094c1…）・question&#95;sha256・カメラ順・プレビューURLが一致（browser-report.json の hash&#95;comparison）。未登録IDは not&#95;found。<br>- カメラ表示: 明治は cam0・cam3 の別動画、Web テニスは cam0。各列にカメラ順と「表示用」の注記（meiji-comparison.png、web-comparison.png）。3・4カメラは合成フレームの単体テストでタイル位置と元フレーム不変を確認。<br>- モデル入力不変: 固定 A1 golden 8件で L1・L2 とも一致（golden-token-report.json）。ラベルはモデル用フレームのコピーにだけ描く。<br>- 導入: README に導入済み環境の更新手順。install でフィルター 1.0.1 → 1.1.0、&#91;local path&#93; と &#91;local path&#93; が各1件。GPU job は training queue 経由（retry job done、12/10 17:01 JST 撮影）。<br>Vercel の2件は build-rate-limit で、この変更とは無関係。 | parent.review-request（レビュー / 要求済み・実行未確認） [行動 549](../activity-978b77b758ad4e73be448baffa0bb8a9-records-0001/README.md#record-20b1a58521ae448280cbcffdce42fee0)<br>実行の結果: [結果 550](../activity-978b77b758ad4e73be448baffa0bb8a9-records-0001/README.md#record-3318d6a9e92d4646b6a5167f62e73998) success / machine: parent.review-request: PRs=4228 / PR &#35;4228 / HEAD b7405badf42c79dc75130efb24b4edf02beed58d、[結果 551](../activity-978b77b758ad4e73be448baffa0bb8a9-records-0001/README.md#record-70d86fa89cdc4db39cf50cb207728539) unknown / machine: parent.review-request: unknown | [記録本文](event-e3ffbdfd9d4c46d580797e130fd5b7df.json)<br>[根拠](https://github.com/Motoki0705/tennis-lab/issues/3911)（内容識別あり・全文復元は未保証）<br>根拠非公開・記録不足: capture&#95;source=parent.review-request; artifact=operation judgement; content&#95;sha256=2aefd627a4da54e7eb8d0dd822e0dec280503facb011e05e9858da36d688a239; private evidence<br>次の記録: [行動 549](../activity-978b77b758ad4e73be448baffa0bb8a9-records-0001/README.md#record-20b1a58521ae448280cbcffdce42fee0) |

直近の観測（受入の判定とは別）: [結果 574](../activity-978b77b758ad4e73be448baffa0bb8a9-records-0002/README.md#record-2d1cca57f716425a8e87871dc196a248) success / machine: Automatic progression: completed / None<br>[行動 575](../activity-978b77b758ad4e73be448baffa0bb8a9-records-0002/README.md#record-ddd45c2b90a148af90b2930e5d86a2aa) merge / 終了（成果受入とは別）

## 全記録の詳細

[全19記録（2ページ）](../activity-978b77b758ad4e73be448baffa0bb8a9-records-0001/README.md)

