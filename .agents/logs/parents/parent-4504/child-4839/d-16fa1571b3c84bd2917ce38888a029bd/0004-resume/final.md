[PR #4845](https://github.com/Motoki0705/tennis-lab/pull/4845) の CI で、基準 main と共通する失敗 22 件に加え、今回の変更による結合試験の失敗が 1 件ありました。Tennis Web は全 3 ジョブ合格です。

追加の失敗は、終了位置の推定根拠を保護する DB の挙動に合わせて試験を修正し、専用 PostgreSQL 17 で合格しました。集計処理への変更はありません。

修正コミット `72343a8c7` は未 push です。規約テスト・結合試験・全セル照合の独立ジョブが完了したら、同じ PR に反映します。

PARENT_RESULT {"schema_version":2,"state":"waiting","wait":{"kind":"local","job_ids":["20261220T065820Z_1646aa7cce5e_tl4839-pg-72343a8c7","20261220T065820Z_3fef93e14213_tl4839-tests-72343a8c7","20261220T065820Z_74e0d74137ca_tl4839-accept-72343a8c7"]},"pr":4845,"head":"72343a8c781022f091b5d6c93e9f435344145a1d","verification":[{"status":"passed","summary":"68a291e6bのTennis Web CI全3ジョブ合格"},{"status":"failed","summary":"68a291e6bの全体CIは基準mainと共通の失敗22件・収集エラー8種に加え、linked_pointが失敗"},{"status":"passed","summary":"linked_pointの試験修正後、専用PostgreSQL 17で合格。DB削除確認済み。pre-commitと変更15ファイルの型検査合格"},{"status":"not_run","summary":"72343a8c7の規約テスト、拡大回帰、結合試験、全セル照合は独立ジョブの結果待ち"}]}