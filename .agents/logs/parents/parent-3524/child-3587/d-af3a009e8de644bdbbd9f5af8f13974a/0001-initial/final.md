#3587 の未分割映像の再構成経路、専用CLI・設定登録・テストを削除し、`codex/parent-3524-issue-3587-primary` の `9a25f828b018cfe3fc02796c7f497f6b1c5b724d` にコミットしました。

- `rg -n "unsegmented"` の残りは、過去の実験記録42行と削除済みモジュールの規約登録8行です。
- analytics のユニット657件・PostgreSQL統合69件が通りました。保存済み Auto release の読込・統計生成も含みます。
- 多視点・共有校正・共有side・匿名ID連結などの回帰211件と、pre-commit の Ruff・mypy が通りました。#3491 は固定入力用 CLI の起動まで確認しました。
- `prepush` は実行中です。成功を確認したターンで push と ready PR 作成へ進みます。 [PR本文案]([local path])

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261205T104602Z_89d30d9b1716_3587-prepush"]}}