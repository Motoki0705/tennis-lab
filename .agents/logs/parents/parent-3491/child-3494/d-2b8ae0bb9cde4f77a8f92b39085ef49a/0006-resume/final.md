[#3502](https://github.com/Motoki0705/tennis-lab/pull/3502) のブランチに、許可された7箇所の終端モード指定をコミットしました。HEAD は `bac303900ba03de1c354427400a8c2683544514a` です。差分はモード引数だけです。

CI で失敗したC19の9件を含む関連 pytest 43件が成功しました。Pythonの6本は `--help`、C21のシェルは `bash -n` が通りました。今回の pre-commit は、変更ファイルが対象外のため両フックとも skip でした。

push 前の規約テストを独立ジョブで実行中です。成功確認後に同じ draft PR へ push し、本文に検証結果を追記します。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261204T150849Z_ff599fc02666_issue3494-prepush-mode"]}}