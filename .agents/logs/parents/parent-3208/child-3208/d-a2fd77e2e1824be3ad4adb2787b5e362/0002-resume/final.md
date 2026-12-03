終了・回収済みrunへの停止要求を省く修正を、`codex/parent-3208-issue-3208-primary` の `60240afb228ad23587822dd33347ccf38301a4a3` にコミットしました。指定のE2E 6ファイルは283件すべて成功しました（pytest 53.97秒、ジョブ全体56.65秒）。コミット時のRuffとmypyも通過しました。

push前の規約テストは、運用文書とPythonテストの変更により `agents-documentation` と `architecture-consumers` を選択し、実行中です。成功を確認してからpushし、ready PRを作成します。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261201T195113Z_134b72ef1326_worktree-expiry-prepush"]}}