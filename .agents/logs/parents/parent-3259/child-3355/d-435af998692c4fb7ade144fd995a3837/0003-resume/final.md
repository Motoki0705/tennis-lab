手動ワーカーの終端通知と自動再開上限の修正を、子 Issue #3355 の ready PR として出し直しました。 [PR #3364](https://github.com/Motoki0705/tennis-lab/pull/3364)

ブランチは `codex/parent-3259-issue-3355-primary`、HEAD は旧 PR と同じ `f529377f3b95fa668f152c5010f0b5fc25518076` です。 [PR #3352](https://github.com/Motoki0705/tennis-lab/pull/3352)

- E2E 36件成功（296.91秒）。終端通知の配送・対応済み処理と、手動再開後の上限回復・既出イベントの再消費防止を確認しました。
- 単体テスト26件成功（0.58秒）。初回の4件の起動失敗は、同じコミットの検証用 `tl-registry` を配置して解消しました。
- pre-commit の Ruff・mypy が成功。push 前の規約テストは127件成功（pytest 68.04秒、コマンド計測71.40秒）。

通知配送はテスト用ソケットで確認しました。新 PR の CI はキュー登録済みです。 [CI 実行](https://github.com/Motoki0705/tennis-lab/actions/runs/47036854785)

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}