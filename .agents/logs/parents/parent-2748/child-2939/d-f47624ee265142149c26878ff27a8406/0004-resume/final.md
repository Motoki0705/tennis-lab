正式レビューの5件を修正し、`8b46f6fc8b268ebb6ac46327a55af58b3bf715e0` を同じ ready PR に push しました。 [PR #2998](https://github.com/Motoki0705/tennis-lab/pull/2998)

打者だけの両方向交換を追加し、observed の点照合に C3 の処理を再利用しました。未分割入力と `unsegmented: pending` を比較 CLI から削除し、4スコープの試合形式照合とセル別の下書き採用根拠を追加しました。

単体436件（15.54秒）、PostgreSQL結合40件（64.52秒）、境界検査48件（76.56秒）、変更Pythonの pre-commit が通過しました。PR CI は Lint が成功し、CPU・PostgreSQL のテストが実行中でした。

空DBからの再現を実行中です。結果を受けて、打者交換と observed の実測差を反映し、knowledge 検証、記録ブランチの push、PR 本文の更新を完了します。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261130T114255Z_48486ce662b4_c5-review-repro"]}}