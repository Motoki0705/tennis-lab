PR #3502 のレビュー5件を `16c73a5be1147fadb89fbd0ad02cc0a50c4f6904` で修正しました。関連 pytest は104件成功し、コミット時の Ruff・mypy も通過しました。

同じ HEAD で、C18 の再採点と固定記録の再現、C23 と旧 C21 のハッシュ照合、PostgreSQL 統合テストを投入しました。両モードの train・val baseline も2回測定し、採点出力を前回と照合します。ジョブ完了後に証拠を確認します。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261205T002830Z_08376b9afb99_issue3494-review-compatibility","20261205T002830Z_f8a353976a01_issue3494-review-baseline"]}}