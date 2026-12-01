CI のパス監査失敗を修正し、`933ffe19f7c7a6e334e295c796959c95b40d9428` を push しました。最新 HEAD で analytics 単体・境界485件（100.94秒）、PostgreSQL 結合40件（76.22秒）、設定監査と契約検査、pre-commit が通過しました。 [PR #2998](https://github.com/Motoki0705/tennis-lab/pull/2998)

初回の空DB再現で、打者交換の対象47打球と observed の時刻対応69/69を確認しました。勝者・終了原因・スコアの一致数は旧集計と同じでした。公開表は、出典6,536件を保持したまま容量上限内に収め、knowledge 検証を通しました。

パス監査修正後の HEAD で空DBから再現中です。完全JSONと公開表24ファイルのバイト一致を確認してから、記録ブランチを push し、PR 本文を更新します。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261130T120346Z_7ec48ad03055_c5-review-final-repro"]}}