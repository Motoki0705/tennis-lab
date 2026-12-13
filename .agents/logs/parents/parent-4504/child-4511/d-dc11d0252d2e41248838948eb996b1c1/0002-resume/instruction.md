## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・PR報告、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261212T174344Z_a2253a2eb097_4511-main-strict",
      "name": "4511-main-strict",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 2224.15,
      "log": "[local path]",
      "log_excerpt": "local_jobs: waiting for local resources (cpu_slots: 9 reserved + 2 requested > 10 limit, memory_mib: 26624 reserved + 6144 requested > 26741 limit)\nlocal_jobs: waiting for local resources (memory_mib: 22528 reserved + 6144 requested > 26741 limit)\nlocal_jobs: waiting for local resources (cpu_slots: 10 reserved + 2 requested > 10 limit, memory_mib: 25600 reserved + 6144 requested > 26741 limit)\nlocal_jobs: waiting for local resources (memory_mib: 22528 reserved + 6144 requested > 26741 limit)\nbuild.log started\n/home/kamimura/projects/tennis-lab/.claude/worktrees/issue-4511-main-528c72ef5/src/tennis_scene/analytics/db/migrations/env.py:30: SAWarning: Can't validate argument 'dialect_options'; can't locate any SQLAlchemy dialect named 'dialect'\n  context.run_migrations()\nbuild.log 0 1118.03 s\ncells 3304 held 2777\nrows {'points': 69, 'match_sequence_points': 69, 'match_sequence_options': 485, 'match_sequence_transitions': 114, 'ball_events': 913, 'serve_attempts': 94}\nDB state removed\nmain total 1130.28 s"
    },
    {
      "job_id": "20261212T174344Z_5038bce55325_4511-branch-best-strict",
      "name": "4511-branch-best-strict",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 2229.442,
      "log": "[local path]",
      "log_excerpt": "build.log started\n./src/tennis_scene/analytics/db/migrations/env.py:30: SAWarning: Can't validate argument 'dialect_options'; can't locate any SQLAlchemy dialect named 'dialect'\n  context.run_migrations()\nbuild.log 0 1140.7 s\ncells 3304 held 2482\nstrict.json started\nstrict.json 0 39.37 s\nholds.json started\nholds.json 0 5.42 s\n{'best_estimate': 2482, 'strict': 2777}\nDB state removed\nbest total 1196.72 s"
    },
    {
      "job_id": "20261212T174345Z_f25f74151db4_4511-analytics-tests",
      "name": "4511-analytics-tests",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 202.013,
      "log": "[local path]",
      "log_excerpt": "local_jobs: waiting for local resources (memory_mib: 23296 reserved + 4096 requested > 26741 limit)\nlocal_jobs: waiting for local resources (cpu_slots: 10 reserved + 1 requested > 10 limit, memory_mib: 26368 reserved + 4096 requested > 26741 limit)\nunit.log started\nunit.log 0 63.01 s\npostgres.log started\npostgres.log 0 123.74 s\nRemoved dedicated test DB"
    },
    {
      "job_id": "20261212T174345Z_f33a09ac3b23_4511-prepush",
      "name": "4511-prepush",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 286.496,
      "log": "[local path]",
      "log_excerpt": "tests/e2e/tennis_scene/test_preflight_cli.py .                           [ 76%]\ntests/e2e/development/test_license_documents.py ........................ [ 85%]\n.......                                                                  [ 88%]\ntests/e2e/development/test_readme_layout.py ............................ [ 98%]\n.....                                                                    [100%]\n\n======================= 275 passed in 280.31s (0:04:40) ========================\nPre-push pytest exited 0 in 285.68s\n\nreal\t4m46.377s\nuser\t4m21.594s\nsys\t0m12.258s"
    }
  ]
}
