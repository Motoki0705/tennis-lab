[PR #2986](https://github.com/Motoki0705/tennis-lab/pull/2986) の major 2件を修正しました。hook の実行先を解析し、波括弧付き変数、絶対パス、`cd`、`PYTHONPATH` 経由の旧起動を検出します。設定更新前から稼働する session は、同じ worktree の旧 hook 2本が直接起動を終了78で拒否すると確認できた場合に `refused_by_target` を出します。

レビューの再現2件は修正前に失敗し、修正後の関連149件と pre-commit は通過しました。実ホストでは `refused_by_target` が10件、旧 session が0件でした。終了1の理由は残存する旧プロセス2件です。

掲示板の全件試験をローカルジョブで起動しました。結果を受け取ったターンで、検証した差分をコミットし、同じ PR に push します。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261130T074540Z_88aa60af241b_issue-2983-major-board"]}}