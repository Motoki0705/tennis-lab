[PR #3631](https://github.com/Motoki0705/tennis-lab/pull/3631) に `b0170c858357a7b25718a9023d329625247dce99` を push しました。base は `main` で、GitHub上の競合は解消済みです。

- V6の位置1,580行とゾーン割合36セルが保存値とAPIで一致しました。Aが得点した32点の終点は候補64、分母17、欠測47で、取り込み前と同じです。
- Alembic の単一head、空DB構築、データ入り `0012` からの更新、旧版のダウングレード拒否を確認しました。
- 対象回帰325件、prepush 290件、pre-commit、OpenAPI・TypeScript契約検査が通りました。

GitHub CI は結果待ちです。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"ci","pr":3631,"head":"b0170c858357a7b25718a9023d329625247dce99","resume_on_success":true,"next_step":"現HEADの全CIチェックを照合し、結果をPRに記録する"}}