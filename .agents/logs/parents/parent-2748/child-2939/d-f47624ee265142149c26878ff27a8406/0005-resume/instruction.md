## parent CLI が確認した待機結果

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認し、失敗や取消があれば原因を修正して再実行する。問題がなければ commit・push・CI待ち、または後続jobの登録へ進む。
親の判断が必要なら、理由と必要な判断を返す。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261130T114255Z_48486ce662b4_c5-review-repro",
      "name": "c5-review-repro",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 625.645,
      "log": "[local path]",
      "log_excerpt": "./src/tennis_scene/analytics/db/migrations/env.py:30: SAWarning: Can't validate argument 'dialect_options'; can't locate any SQLAlchemy dialect named 'dialect'\n  context.run_migrations()\n./src/tennis_scene/analytics/db/migrations/env.py:30: SAWarning: Can't validate argument 'dialect_options'; can't locate any SQLAlchemy dialect named 'dialect'\n  context.run_migrations()"
    }
  ]
}
