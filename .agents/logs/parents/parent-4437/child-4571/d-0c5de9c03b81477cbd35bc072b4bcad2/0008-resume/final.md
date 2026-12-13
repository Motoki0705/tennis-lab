[PRのCI](https://github.com/Motoki0705/tennis-lab/actions/runs/49081122058) と [mainのCI](https://github.com/Motoki0705/tennis-lab/actions/runs/49081124343) は実行中です。完了待ちと、収集エラー・PostgreSQLを含む失敗差分の比較を独立jobに登録しました。

HEADは `9c74bd5df` のままです。再開後、PR固有の失敗があれば修正前に報告します。

PARENT_RESULT {"schema_version":2,"state":"waiting","wait":{"kind":"local","job_ids":["20261213T072233Z_bb9633326cf1_i4571-merged-ci-compare"]},"pr":4643,"head":"9c74bd5dfcde4089bc7efc28a0ec7d8cf1bca7d3","verification":[{"status":"passed","summary":"指定HEADとPR・リモートbranchの一致を確認。変更・pushなし"},{"status":"not_run","summary":"指定された両CIの完了と、収集エラー・PostgreSQLを含む失敗差分の比較結果を待機中"}]}