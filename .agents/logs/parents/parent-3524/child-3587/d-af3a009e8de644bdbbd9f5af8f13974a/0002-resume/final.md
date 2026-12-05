#3587 の未分割映像の再構成経路と専用CLI・設定登録を削除し、ready PR [#3592](https://github.com/Motoki0705/tennis-lab/pull/3592) を作成しました。CIは起動済みです。

ブランチ `codex/parent-3524-issue-3587-primary`  
HEAD `9a25f828b018cfe3fc02796c7f497f6b1c5b724d`

- analytics 726件、多視点・共有校正・共有side・匿名ID連結などの回帰211件、prepush 440件が成功しました。pre-commit の Ruff・mypy も通過しました。
- 保存済み Auto release の読込テストは、共通の保存APIで入力を作る形に変更し、PostgreSQLで取込から統計生成まで確認しました。`unsegmented` の参照は過去の記録42行と削除済みモジュールの規約登録8行です。
- #3491 は固定入力用CLIの起動まで確認しました。実データでの全試合再計算は未実施です。

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}