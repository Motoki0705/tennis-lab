[PR #3364](https://github.com/Motoki0705/tennis-lab/pull/3364) の major 2件を `68456bafbec4d6bb71a6234fb93e9cb5ffe4bcd0` にコミットしました。

- 停止確定時に終端通知を保存し、`stop-worker` の応答に `worker_result_id` を返して対応済みにします。元の `run-worker` と処理が重なっても、通知の保存と配送は1回でした。
- 自動再開が起動前に拒否された場合は、その予約のイベントだけを差し戻します。回数が0に戻り、手動再開後に同じイベントで自動再開できることを確認しました。

追加した回帰テスト2件で修正前の不具合を再現し、修正後に成功を確認しました。単体26件と pre-commit の Ruff・mypy も成功しました。関連する回帰テストと push 前の規約テストを実行中です。両方の成功を確認してから同じ PR に push し、本文に結果を追記します。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261203T045842Z_49a1282c2f24_issue-3355-review-regressions","20261203T045842Z_b8b0140ace4e_issue-3355-review-prepush"]}}