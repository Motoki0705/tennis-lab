互換表16件、ソースハッシュの旧版への正規化、旧選手ID連結マーカーの照合を削除しました。実行キーは現行ソースの SHA-256 から生成します。`Closes #3561` を付けた [PR #3570](https://github.com/Motoki0705/tennis-lab/pull/3570) をレビュー可能な状態で作成しました。

ブランチは `codex/parent-3524-issue-3561-primary`、HEAD は `177b9e3950d5b5d221a484f243e67a46470576dc` です。

固定シーンの読込・照合を含む analytics 727件と、現行キーでの保存・`load`・公開スキップを含む関連回帰105件が通りました。pre-commit と最終 HEAD の prepush 440件も成功しました。固定クリップの GPU 再計算は未実施です。 [CI は実行中です](https://github.com/Motoki0705/tennis-lab/actions/runs/47498426500)。

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}