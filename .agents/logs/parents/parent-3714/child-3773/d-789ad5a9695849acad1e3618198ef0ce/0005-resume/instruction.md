## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・PR報告、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261207T212719Z_f2f1a7a9d819_meiji-v6-3773-current-prepare",
      "name": "meiji-v6-3773-current-prepare",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 1088.129,
      "log": "[local path]",
      "log_excerpt": "  \"ingest_run_id\": 1\n}\nauto-gt-upgrade\nauto-gt-schema\n./src/tennis_scene/analytics/db/migrations/env.py:30: SAWarning: Can't validate argument 'dialect_options'; can't locate any SQLAlchemy dialect named 'dialect'\n  context.run_migrations()\nauto-ingest\ngt-ingest\ngt-hitter\ngt-geometry\ngt-identity\ngt-outcome-gt"
    }
  ]
}
