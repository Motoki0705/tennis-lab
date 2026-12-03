major 2件を修正し、同じブランチ `codex/parent-3259-issue-3355-primary` に push しました。新しい HEAD は `68456bafbec4d6bb71a6234fb93e9cb5ffe4bcd0` です。PR 本文の「レビュー指摘への対応」に実装と検証結果を追記しました。 [PR #3364](https://github.com/Motoki0705/tennis-lab/pull/3364)

- `stop-worker` は終了と回収を確認した run の終端通知を保存し、応答に `worker_result_id` を返して対応済みにします。元の `run-worker` と処理が重なっても、通知の保存と配送は1回でした。
- 自動再開が起動前に拒否されたときは、その予約で追加したイベントだけを差し戻します。回数が0に戻り、手動再開後に同じイベントで自動再開できることを確認しました。

追加した回帰テスト2件は修正前に失敗し、修正後に成功しました。関連 E2E 20件・単体26件が成功（141.79秒）。pre-commit の Ruff・mypy と、push 前の規約テスト127件も成功しました（pytest 65.54秒、コマンド計測69.01秒）。新 HEAD の CI は起動済みです。 [CI 実行](https://github.com/Motoki0705/tennis-lab/actions/runs/47039647165)

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}