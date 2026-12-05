レビュー round 1 の major 2件を修正し、同じ ready PR に push しました。HEAD は `3fa4f5ebfa448f342c95963203292d66550c77a9`、base は #3632 の `codex/parent-3538-issue-3610-primary` です。 [PR #3631](https://github.com/Motoki0705/tennis-lab/pull/3631)

- ゾーン割合の候補を各局面で片側2枠とし、所属不明の元行は理由別に1回ずつ返すようにしました。V6でAが得点した32点の終点は候補64、分母17、欠測47で、保存値とAPIが一致しました。位置1,580行とゾーン割合36セルも全件照合しました。
- Alembic の履歴を `0011` → `0012` → `0013_positioning` につなぎました。`RevisionMap` で head が1本であること、`build-v6.sh` による空DB構築、データ入りの `0012` からの更新を確認しました。

対象回帰293件、prepush 290件、pre-commit、TypeScript契約型検査が通りました。床面位置の絶対誤差は未計測です。GitHub CI の起動を確認し、結果の確認は親に引き継ぎます。

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}