## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・PR報告、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261212T184953Z_274f1daa0fe7_4511-main-7f7448c",
      "name": "4511-main-7f7448c",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 1519.707,
      "log": "[local path]",
      "log_excerpt": "local_jobs: waiting for local resources (cpu_slots: 10 reserved + 2 requested > 10 limit)\nlocal_jobs: waiting for local resources (cpu_slots: 9 reserved + 2 requested > 10 limit)\nlocal_jobs: waiting for local resources (cpu_slots: 10 reserved + 2 requested > 10 limit)\nbuild.log started\n/home/kamimura/projects/tennis-lab/.claude/worktrees/issue-4511-main-528c72ef5/src/tennis_scene/analytics/db/migrations/env.py:30: SAWarning: Can't validate argument 'dialect_options'; can't locate any SQLAlchemy dialect named 'dialect'\n  context.run_migrations()\nbuild.log 0 1016.48 s\ncells 3304 held 2777\nrows {'points': 69, 'match_sequence_points': 69, 'match_sequence_options': 485, 'match_sequence_transitions': 114, 'ball_events': 913, 'serve_attempts': 94}\nDB state removed\nmain total 1029.04 s"
    },
    {
      "job_id": "20261212T184954Z_fcc882c01fd8_4511-best-4e12fe4",
      "name": "4511-best-4e12fe4",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 2242.761,
      "log": "[local path]",
      "log_excerpt": "./src/tennis_scene/analytics/db/migrations/env.py:30: SAWarning: Can't validate argument 'dialect_options'; can't locate any SQLAlchemy dialect named 'dialect'\n  context.run_migrations()\nbuild.log 0 986.07 s\ncells 3304 held 2452\nrows {'points': 69, 'match_sequence_points': 69, 'match_sequence_options': 485, 'match_sequence_transitions': 114, 'ball_events': 913, 'serve_attempts': 94}\nstrict.json started\nstrict.json 0 34.18 s\nholds.json started\nholds.json 0 4.39 s\n{'best_estimate': 2452, 'strict': 2777}\nDB state removed\nbest total 1034.22 s"
    },
    {
      "job_id": "20261212T184954Z_863522211f30_4511-tests-4e12fe4",
      "name": "4511-tests-4e12fe4",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 487.508,
      "log": "[local path]",
      "log_excerpt": "local_jobs: waiting for local resources (cpu_slots: 10 reserved + 1 requested > 10 limit)\nunit.log started\nunit.log 0 91.45 s\npostgres.log started\npostgres.log 0 166.99 s\nRemoved dedicated test DB"
    },
    {
      "job_id": "20261212T184954Z_4e346c36df16_4511-prepush-4e12fe4",
      "name": "4511-prepush-4e12fe4",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 790.8,
      "log": "[local path]",
      "log_excerpt": "tests/e2e/tennis_scene/test_preflight_cli.py .                           [ 76%]\ntests/e2e/development/test_license_documents.py ........................ [ 85%]\n.......                                                                  [ 88%]\ntests/e2e/development/test_readme_layout.py ............................ [ 98%]\n.....                                                                    [100%]\n\n======================= 275 passed in 283.70s (0:04:43) ========================\nPre-push pytest exited 0 in 293.18s\n\nreal\t4m53.791s\nuser\t4m16.738s\nsys\t0m13.210s"
    }
  ]
}
