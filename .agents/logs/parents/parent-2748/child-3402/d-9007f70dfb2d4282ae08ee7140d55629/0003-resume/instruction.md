## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・CI待ち、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261203T095325Z_a3c6605a24be_c22-c14-acceptance",
      "name": "c22-c14-acceptance",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 475.557,
      "log": "[local path]",
      "log_excerpt": "data/tennis_multiview/processed/meiji_4cam/benchmarks/multiview-v6/SHA256SUMS: OK\nVerified 345 ball arrays and 69 rule streams in 9.73 s\n./src/tennis_scene/analytics/db/migrations/env.py:30: SAWarning: Can't validate argument 'dialect_options'; can't locate any SQLAlchemy dialect named 'dialect'\n  context.run_migrations()\ndata/tennis_multiview/processed/meiji_4cam/benchmarks/multiview-v6/manifest.json: OK\ndata/tennis_multiview/processed/meiji_4cam/benchmarks/multiview-v6/SHA256SUMS: OK\ndata/tennis_multiview/processed/meiji_4cam/benchmarks/multiview-v5/SHA256SUMS: OK\ndata/tennis_multiview/processed/meiji_4cam/benchmarks/multiview-v6-identity/24d1c297f9a5e37a9eee461264036a31f0029fc4b1dbbc68bc3993c6a401c955/match_default/player_identity_links.json: OK\ncomparison.json: OK\nhitter-reference-v6.csv: OK\nv6-input-audit.json: OK\nC14: 345 NPY hashes, 69 rule streams, and three frozen artifacts verified"
    }
  ]
}
