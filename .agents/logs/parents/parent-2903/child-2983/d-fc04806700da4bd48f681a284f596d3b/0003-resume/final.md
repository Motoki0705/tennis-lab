正式レビューの major 2件を修正し、既存の [PR #2986](https://github.com/Motoki0705/tennis-lab/pull/2986) に push しました。

- Branch `codex/parent-2903-issue-2983-primary`
- HEAD `e05d6d95224149967ac07d5a85751dd644124623`

`test_hook_command_resolution_controls_legacy_exit` で、波括弧付き変数、絶対パス、`cd`、`PYTHONPATH` 経由の旧 hook を検出することを確認しました。`test_session_start_requires_refusal_in_the_sessions_worktree` では、設定だけ更新した旧 worktree は終了1となり、更新後に始まった session は終了0となることを確認しました。

掲示板の全235件、旧コード検出・文書・直接起動拒否などの149件、pre-commit が通過しました。実ホストでは旧 session 0件、`refused_by_target` 10件で、残存する旧プロセス2件により終了1でした。警告の根拠は C5 切替前の両 hook の実行先が直接起動を拒否することです。session 内の再読込状況は未確認です。

対象HEADのCI起動を確認し、完了確認は親のレビュー進行へ引き渡します。[CI run](https://github.com/Motoki0705/tennis-lab/actions/runs/46376703799)

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}