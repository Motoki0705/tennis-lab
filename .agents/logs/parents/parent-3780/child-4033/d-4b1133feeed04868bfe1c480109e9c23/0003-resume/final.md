目録から統計までの共通処理を `89c9e45ab8e0e888a87b462c43a5192777291a2d` にコミットしました。pre-commit の Ruff と mypy は合格しました。

既定の `reviewed_sequence` は人のレビューを待ち、`annotated_sequence` は明示指定で別ディレクトリに出力します。採否方針は導出・strict・監査済みファイルから選びます。Web 配備の `FACT_POLICY` 契約は維持しています。

`match_001` の同一方針による全表・全セル比較、合成試合での待機・再開・改変拒否、影響範囲と規約のテストを独立ジョブで起動しました。直列の予備テストは55秒の上限に達したため、対象一式を独立ジョブで再実行しています。動画入口への接続は #3989 のマージ後です。

PARENT_RESULT {"schema_version":2,"state":"waiting","wait":{"kind":"local","job_ids":["20261209T002958Z_6a64772d617d_issue-4033-match001-parity","20261209T002958Z_e5ed3de16f01_issue-4033-managed-synthetic","20261209T002958Z_814cd810a29d_issue-4033-unit-and-conventions"]},"pr":null,"head":"89c9e45ab8e0e888a87b462c43a5192777291a2d","verification":[{"status":"passed","summary":"対象コミットでpre-commitのRuff・mypy、変更したシェルの構文検査が合格"},{"status":"not_run","summary":"match_001の全表・全セル比較、実PostgreSQLでの合成試合、対象pytestと規約テストは独立ジョブで実行中"}]}