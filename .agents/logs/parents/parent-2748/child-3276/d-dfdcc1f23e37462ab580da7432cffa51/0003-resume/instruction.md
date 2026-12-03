## parent CLI が確認した待機結果

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認し、失敗や取消があれば原因を修正して再実行する。問題がなければ commit・push・CI待ち、または後続jobの登録へ進む。
親の判断が必要なら、理由と必要な判断を返す。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261203T001847Z_f62579805697_c14-v6-reference",
      "name": "c14-v6-reference",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 1273.268,
      "log": "[local path]",
      "log_excerpt": "  context.run_migrations()\nCompleted v6_a in 627.77 seconds\ndata/tennis_multiview/processed/meiji_4cam/benchmarks/multiview-v6/manifest.json: OK\ndata/tennis_multiview/processed/meiji_4cam/benchmarks/multiview-v6/SHA256SUMS: OK\ndata/tennis_multiview/processed/meiji_4cam/benchmarks/multiview-v5/SHA256SUMS: OK\ndata/tennis_multiview/processed/meiji_4cam/benchmarks/multiview-v6-identity/24d1c297f9a5e37a9eee461264036a31f0029fc4b1dbbc68bc3993c6a401c955/match_default/player_identity_links.json: OK\n./src/tennis_scene/analytics/db/migrations/env.py:30: SAWarning: Can't validate argument 'dialect_options'; can't locate any SQLAlchemy dialect named 'dialect'\n  context.run_migrations()\nCompleted v6_b in 634.89 seconds\n20c7045f719b19f195a9dff9be16b7c6b9868f6c6f0f6b325ff8e31f353404e1  comparison.json\n6d43d84a77379d11b8d890b3ea310c12a0163dd0c035fc6e931a56345891acd2  hitter-reference-v6.csv\n13fc724477bdc0313a30daee763fb0bd5dbf0d6db9b2136b4f51b7b167fbfff4  v6-input-audit.json"
    },
    {
      "job_id": "20261203T001853Z_ce90e99f1ffb_c14-v5-comparison",
      "name": "c14-v5-comparison",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 2138.543,
      "log": "[local path]",
      "log_excerpt": "local_jobs: waiting for local resources (cpu_slots: 7 reserved + 4 requested > 10 limit)\nlocal_jobs: waiting for local resources (cpu_slots: 10 reserved + 4 requested > 10 limit, memory_mib: 24576 reserved + 9216 requested > 26741 limit)\nlocal_jobs: waiting for local resources (cpu_slots: 8 reserved + 4 requested > 10 limit, memory_mib: 19456 reserved + 9216 requested > 26741 limit)\nlocal_jobs: waiting for local resources (cpu_slots: 10 reserved + 4 requested > 10 limit, memory_mib: 23552 reserved + 9216 requested > 26741 limit)\ndata/tennis_multiview/processed/meiji_4cam/benchmarks/multiview-v5/SHA256SUMS: OK\n./src/tennis_scene/analytics/db/migrations/env.py:30: SAWarning: Can't validate argument 'dialect_options'; can't locate any SQLAlchemy dialect named 'dialect'\n  context.run_migrations()\nCompleted v5 in 854.47 seconds"
    },
    {
      "job_id": "20261203T001853Z_2e6c46da811f_c14-v6-demo",
      "name": "c14-v6-demo",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 2752.479,
      "log": "[local path]",
      "log_excerpt": "local_jobs: waiting for local resources (cpu_slots: 8 reserved + 4 requested > 10 limit, memory_mib: 19456 reserved + 9216 requested > 26741 limit)\nlocal_jobs: waiting for local resources (cpu_slots: 9 reserved + 4 requested > 10 limit, memory_mib: 22528 reserved + 9216 requested > 26741 limit)\nlocal_jobs: waiting for local resources (cpu_slots: 8 reserved + 4 requested > 10 limit, memory_mib: 19456 reserved + 9216 requested > 26741 limit)\ndata/tennis_multiview/processed/meiji_4cam/benchmarks/multiview-v6/manifest.json: OK\ndata/tennis_multiview/processed/meiji_4cam/benchmarks/multiview-v6/SHA256SUMS: OK\n29c4c1405e3138ce54d5bb9f04f61942f063879342705efb2db88ecc4e3e1f5a  outputs/c14/demo/source-statistics.csv\n29c4c1405e3138ce54d5bb9f04f61942f063879342705efb2db88ecc4e3e1f5a  outputs/c14/demo/restored-statistics.csv\n21014143 outputs/c14/hf-v6/meiji_4cam_video_000_gt.sql\n16688143 outputs/c14/demo/source-statistics.csv\n37702286 total\nCompleted demo in 834.01 seconds\n1dc15ee7907c1da59ab5604b587d6c1f1a889135a0f99936f314a082967d9c67  meiji_4cam_video_000_gt.sql"
    }
  ]
}
