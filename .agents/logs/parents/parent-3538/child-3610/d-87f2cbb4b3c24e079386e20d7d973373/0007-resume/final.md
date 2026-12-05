CI の2件の失敗を再現し、テストを修正しました。0012 のサーブ分析の保護を確認したうえで、0011 のショット分析と 0007 の Auto スコアの保護まで検証できるようにしました。マイグレーション自体の変更は不要でした。

修正後は対象2件と pre-commit が通過しました。コミットは `451136307a050127051a6c4bf97e3cab02eef62d` です。担当専用 PostgreSQL での analytics 結合テスト全件と prepush の成功を確認してから、同じ PR #3632 へ push します。390px の失敗は #3648 の担当範囲です。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261205T151428Z_e14f105afe42_postgres-3610-downgrade","20261205T151432Z_07f135727053_prepush-3610-downgrade"]}}