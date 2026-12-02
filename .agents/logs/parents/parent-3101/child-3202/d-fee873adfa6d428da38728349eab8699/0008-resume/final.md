残りのCPU検証は20,372件成功、76件失敗、109件スキップでした。PostgreSQLは43件すべて成功しました。

失敗した76件は、worktreeが参照する共有ストレージのパス設定73件、子プロセスが使うPythonに `pidfd_open` がないケース2件、ランナー環境変数を継承した親CLIの計測テスト1件です。同じ差分を独立した検証用checkoutに適用し、CI相当のCPU環境で76件を再実行するジョブを登録しました。現在はCPU枠の空き待ちです。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261202T061228Z_bdd714348d61_pr3219-selfcheck-clean-checkout"]}}