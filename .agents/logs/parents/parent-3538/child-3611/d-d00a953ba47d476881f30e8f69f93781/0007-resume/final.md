#3631 のブランチに `origin/main` を取り込み、競合3件を解消しました。HEAD は `b0170c858357a7b25718a9023d329625247dce99` です。main のサーブ集計と降格拒否テストを採用し、位置指標 v2 と `0013_positioning` を保持しました。

Alembic の単一headと指標定義の単体テスト2件、pre-commit、TypeScript契約型検査が通りました。OpenAPI を再生成し、コミット済みの契約と一致することも確認しました。

専用 PostgreSQL での空DB構築とV6照合、データ入り `0012` の更新を含む関連回帰、prepush を投入しました。結果を確認してから push し、PRのCI結果を照合します。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261205T172901Z_3d7f26c7fe94_positioning-main-v6","20261205T172901Z_6f9614f5af1d_positioning-main-regression","20261205T172901Z_ff5b8707bca8_positioning-main-prepush"]}}