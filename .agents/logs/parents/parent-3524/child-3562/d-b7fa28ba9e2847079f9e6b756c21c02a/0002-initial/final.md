#3562 の後方互換5項目を削除し、`codex/parent-3524-issue-3562-primary` にコミットしました。HEAD は `e413c31bb2b6d4587299697aa1d9a8efcbbc2d88` です。

削除対象の参照は `src`・`scripts`・`tests`・`docs` で各項目とも0件でした。関連テスト213件と analytics 単体テスト658件が通り、Ruff・mypy も通過しました。analytics の不足依存は `uv.lock` の版を一時ディレクトリに配置して補いました。

PostgreSQL 結合テストと prepush は同じ HEAD で投入済みです。両方の成功を確認した後に push し、ready PR を作成します。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261205T082333Z_4a5a2cd2357c_analytics-postgres-3562","20261205T082333Z_526cdf834914_prepush-3562"]}}