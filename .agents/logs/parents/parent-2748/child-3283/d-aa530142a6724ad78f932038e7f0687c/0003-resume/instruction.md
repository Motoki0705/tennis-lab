## parent CLI が確認した待機結果

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認し、失敗や取消があれば原因を修正して再実行する。問題がなければ commit・push・CI待ち、または後続jobの登録へ進む。
親の判断が必要なら、理由と必要な判断を返す。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261203T043034Z_119f0c65f4d2_c17-prepush",
      "name": "c17-prepush",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 447.138,
      "log": "[local path]",
      "log_excerpt": "854 nodes (803 run, 51 group) in ./knowledge/nodes — 0 error(s), 0 warning(s).\nrun agents-documentation ('knowledge/runs/run-meiji-v6-error-propagation-pilot/README.md' matches '**[local path]')"
    },
    {
      "job_id": "20261203T042940Z_6f7f90bd77fb_c17-pr-control",
      "name": "c17-pr-control",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 495.63,
      "log": "[local path]",
      "log_excerpt": "data/tennis_multiview/processed/meiji_4cam/benchmarks/multiview-v6/SHA256SUMS: OK\nVerified 345 ball arrays and 69 rule streams in 6.34 s\n./src/tennis_scene/analytics/db/migrations/env.py:30: SAWarning: Can't validate argument 'dialect_options'; can't locate any SQLAlchemy dialect named 'dialect'\n  context.run_migrations()\ndata/tennis_multiview/processed/meiji_4cam/benchmarks/multiview-v6/manifest.json: OK\ndata/tennis_multiview/processed/meiji_4cam/benchmarks/multiview-v6/SHA256SUMS: OK\ndata/tennis_multiview/processed/meiji_4cam/benchmarks/multiview-v5/SHA256SUMS: OK\ndata/tennis_multiview/processed/meiji_4cam/benchmarks/multiview-v6-identity/24d1c297f9a5e37a9eee461264036a31f0029fc4b1dbbc68bc3993c6a401c955/match_default/player_identity_links.json: OK\ncomparison.json: OK\nhitter-reference-v6.csv: OK\nv6-input-audit.json: OK"
    }
  ]
}
