## parent CLI が確認した待機結果

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認し、失敗や取消があれば原因を修正して再実行する。問題がなければ commit・push・CI待ち、または後続jobの登録へ進む。
親の判断が必要なら、理由と必要な判断を返す。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261203T034941Z_ceccd886760e_c17-registered-pilot",
      "name": "c17-registered-pilot",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 1792.804,
      "log": "[local path]",
      "log_excerpt": "E1-0.1-s42 committed both DB scopes and C5 comparisons in 27.02 s\nE1-0.1-s43 committed both DB scopes and C5 comparisons in 27.33 s\nE1-0.3-s42 committed both DB scopes and C5 comparisons in 23.62 s\nE1-0.3-s43 committed both DB scopes and C5 comparisons in 23.74 s\nE2-0.1-s42 committed both DB scopes and C5 comparisons in 29.82 s\nE2-0.1-s43 committed both DB scopes and C5 comparisons in 29.48 s\nE2-0.3-s42 committed both DB scopes and C5 comparisons in 29.47 s\nE2-0.3-s43 committed both DB scopes and C5 comparisons in 31.52 s\nE4-1-s42 committed both DB scopes and C5 comparisons in 27.22 s\nE4-1-s43 committed both DB scopes and C5 comparisons in 26.69 s\nE4-5-s42 committed both DB scopes and C5 comparisons in 26.44 s\nE4-5-s43 committed both DB scopes and C5 comparisons in 26.41 s"
    },
    {
      "job_id": "20261203T034942Z_e79abee93a4b_c17-final-control",
      "name": "c17-final-control",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 441.579,
      "log": "[local path]",
      "log_excerpt": "data/tennis_multiview/processed/meiji_4cam/benchmarks/multiview-v6/SHA256SUMS: OK\nVerified 345 ball arrays and 69 rule streams in 8.05 s\n./src/tennis_scene/analytics/db/migrations/env.py:30: SAWarning: Can't validate argument 'dialect_options'; can't locate any SQLAlchemy dialect named 'dialect'\n  context.run_migrations()\ndata/tennis_multiview/processed/meiji_4cam/benchmarks/multiview-v6/manifest.json: OK\ndata/tennis_multiview/processed/meiji_4cam/benchmarks/multiview-v6/SHA256SUMS: OK\ndata/tennis_multiview/processed/meiji_4cam/benchmarks/multiview-v5/SHA256SUMS: OK\ndata/tennis_multiview/processed/meiji_4cam/benchmarks/multiview-v6-identity/24d1c297f9a5e37a9eee461264036a31f0029fc4b1dbbc68bc3993c6a401c955/match_default/player_identity_links.json: OK\ncomparison.json: OK\nhitter-reference-v6.csv: OK\nv6-input-audit.json: OK"
    }
  ]
}
