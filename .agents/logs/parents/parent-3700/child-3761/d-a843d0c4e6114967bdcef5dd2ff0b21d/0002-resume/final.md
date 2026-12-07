台帳が一時的に競合した場合、担当と世代を照合し、同じ修正IDで最大3回再試行するようにしました。競合が続く場合は、原因と対象PRに絞った `merge-continue` を返します。

受領待ち2件と並行した回帰テストでは、予約前と起動直前の競合から復帰し、5件の指摘が同じ作成セッションに一度だけ届きました。重点テスト5件とpre-commitは合格済みです。

ローカルHEADは `6a8cd890c0c60e4678be76f014ebde77eff58f8b` です。このHEADの回帰テストとpush前の規約テストを投入しました。成功を確認してから既存のPRにpushします。[PR #3768](https://github.com/Motoki0705/tennis-lab/pull/3768)

PARENT_RESULT {"schema_version":2,"state":"waiting","wait":{"kind":"local","job_ids":["20261207T133358Z_9801cf395cde_issue-3761-contention-prepush","20261207T133416Z_1b757d02338e_issue-3761-contention-regression"]},"pr":null,"head":"6a8cd890c0c60e4678be76f014ebde77eff58f8b","verification":[{"status":"passed","summary":"重点テスト5件に合格。受領待ち2件と並行した台帳競合から、5件の指摘を同じ作成セッションに一度だけ直送した"},{"status":"passed","summary":"最終コミットのpre-commitと、PR #3764の保存記録の写しの照合に合格"},{"status":"not_run","summary":"最終HEADの回帰・規約テストはjobに投入済み。規約テストは実行中、回帰テストは資源枠待ち"}]}