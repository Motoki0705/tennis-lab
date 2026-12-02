#3174 の修正を `codex/parent-3174-issue-3174-primary` にステージしました。期限削除では保存済みの `id` と `admin_identity` を維持し、HEADは最新のGit登録から更新します。`State.save()` は読込時と同じ検査を行い、不正なstateをファイルの置き換え前に拒否します。

回帰テストは新規2件と既存1件の計3件です。修正前は再スキャン時の `malformed worktree record`、identityの上書き、不正保存の受理をそれぞれ再現しました。修正後は3件すべて成功（2.16秒）し、pre-commitのRuffとmypyも通過しました。

指定6ファイルの280件はローカルジョブで実行中です。結果確認後にコミット、push前の規約テスト、ready PRの作成へ進みます。実機stateの6件の修復と日次実行の確認は、merge後に親が担当します。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261201T163526Z_ad877e08e71e_worktree-cleanup-3174-e2e"]}}