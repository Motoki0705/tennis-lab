#3259 の手動ワーカー終端通知漏れと自動再開上限の累積を修正し、ready PR を作成しました。[PR #3352](https://github.com/Motoki0705/tennis-lab/pull/3352)

- 手動起動したターンは、待機宣言がなくても担当セッション・世代に終端通知を1件だけ記録します。`wait-worker` と `inspect-worker` は同じ通知IDを返します。
- 自動再開の上限は、親の手動起動・再開・セッション置換から10回です。消費済みイベントの履歴は委任全体で保持します。`followup.auto_resumes` は新しい系列では直近の手動起動から数え、旧形式では累積値を読みます。`state.json` の移行は不要です。

ブランチは `codex/parent-3259-issue-3259-primary`、HEAD は `f529377f3b95fa668f152c5010f0b5fc25518076` です。

修正前の回帰テストで両不具合を再現しました。修正後は E2E 28件、単体98件、push 前の規約テスト127件が成功し、pre-commit の ruff・mypy も通過しました。配送はテスト用の受信ソケットで確認済みで、実運用セッションでの受信は未確認です。[GitHub CI は実行中](https://github.com/Motoki0705/tennis-lab/actions/runs/47030270908)です。

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}