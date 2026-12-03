#3208 の修正をpushし、ready PRを作成しました。[PR #3210](https://github.com/Motoki0705/tennis-lab/pull/3210)

- ブランチ `codex/parent-3208-issue-3208-primary`
- HEAD `60240afb228ad23587822dd33347ccf38301a4a3`

回収済みのrunでは、`status` の契約と終了証拠を照合し、停止要求0件でworktreeを削除できることを確認しました。修正前は同じケースで `stop` が1回呼ばれ、期限削除が終了コード1を返しました。回収未確認またはプロセス生存中のrunでは、`stop` の失敗時にworktreeとGit登録が残ることも確認しました。

- 指定E2E 6ファイルは283件成功（53.97秒）。
- push前の規約テストは120件成功（pytest 58.16秒、コマンド全体61.18秒）。
- pre-commitのRuffとmypyは成功。任意の整形チェックではベースにもある整形差分を検出しました。

PR CIは実行中です。[CI実行](https://github.com/Motoki0705/tennis-lab/actions/runs/46731679660)

実機3件の削除は、mergeと有効世代の確認後、親が次の日次実行で照合します。

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}