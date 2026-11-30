#2983 を実装し、[PR #2986](https://github.com/Motoki0705/tennis-lab/pull/2986) を ready で作成しました。

- Branch `codex/parent-2903-issue-2983-primary`
- HEAD `c74cf8670ea663266034b9da80f891901133ece7`

`tl ops legacy` は、稼働中の旧プロセスと旧 hook・callback を使いうる session を終了1の条件にしました。未使用の旧 worktree と、再読込が未確認の `SessionStart` は警告として表示します。掲示板の `--to all` は active な担当の集合・session・generation が変わった場合に、保存前に投稿全体を拒否します。初回移行の手順11も更新しました。

実ホストでは、修正版の旧 session 検出は10件から0件になりました。旧プロセスの `parent.worker_monitor` と `herdr_labels.agy_tui` が残っているため、終了値は1でした。警告は旧 worktree 283件、`SessionStart` の再読込未確認10件、読取不能プロセス6件でした。

関連4ファイルの432件と pre-commit の ruff・mypy が通過しました。一括試験は見積もりを超え、135.60秒でした。対象HEADのCI起動を確認し、完了確認は親のレビュー進行へ引き渡します。[CI run](https://github.com/Motoki0705/tennis-lab/actions/runs/46373055379)

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}