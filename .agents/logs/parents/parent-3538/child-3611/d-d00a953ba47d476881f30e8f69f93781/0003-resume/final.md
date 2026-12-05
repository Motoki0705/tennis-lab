[PR #3631](https://github.com/Motoki0705/tennis-lab/pull/3631) の major 2件を修正し、両依存PRを取り込んだ HEAD は `360aeead7bae94a0e7037de67b8bb5c282d8cb92` です。

1. ゾーン割合の候補を、勝敗が確定した各局面で片側2枠に修正しました。終点が欠測の1点で、勝者側・敗者側とも候補2、欠測2になることを API 結合テストで確認しました。所属不明の元行4件は `coverage.unassignedByReason` に記録します。
2. Alembic を `0011 → 0012 → 0013_positioning` に接続しました。単一 head と、データ入り `0012` からの更新・既存行の保持をテストで確認しました。

最終HEADの pre-commit と TypeScript 型検査は成功しました。空DBからの V6 構築、回帰、prepush の成功後に、base を `codex/parent-3538-issue-3610-primary` に変更し、同じ PR へ push します。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261205T140740Z_f07916b7d24c_positioning-review1-v6","20261205T140740Z_d154f491dbd5_positioning-review1-regression","20261205T140740Z_27f628dc8584_positioning-review1-prepush"]}}