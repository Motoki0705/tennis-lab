## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・PR報告、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261212T201609Z_c0d76f601770_4511-best-c04e9823c",
      "name": "4511-best-c04e9823c",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 271.198,
      "log": "[local path]",
      "log_excerpt": "cells 3304 held 2094\nrows {'points': 69, 'match_sequence_points': 69, 'match_sequence_options': 485, 'match_sequence_transitions': 114, 'ball_events': 913, 'serve_attempts': 94}\nstrict.json started\nstrict.json 0 41.98 s\nholds.json started\nholds.json 0 4.98 s\n{'best_estimate': 2094, 'strict': 2777}\nDB state removed\nbest total 234.49 s\n{'main_strict_cells': 3304, 'branch_strict_cells': 3304, 'best_cells': 3304, 'same_generation': False, 'new': 0, 'missing': 0, 'strict_differences': 0, 'by_field': {}, 'strict_best_inventory_differences': 0, 'resolved': 683, 'newly_held': 0}\ngame cells tracing an excluded nonclosing boundary 12\nNo changes in values, numerators, denominators, bounds or holds vs 55d3b4f19afab21af928efcc25cd2c96466caaa9"
    },
    {
      "job_id": "20261212T201610Z_c6560a071e31_4511-tests-c04e9823c",
      "name": "4511-tests-c04e9823c",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 397.522,
      "log": "[local path]",
      "log_excerpt": "local_jobs: waiting for local resources (memory_mib: 25600 reserved + 4096 requested > 26741 limit)\nlocal_jobs: waiting for local resources (memory_mib: 26624 reserved + 4096 requested > 26741 limit)\nunit.log started\nunit.log 0 66.84 s\npostgres.log started\npostgres.log 0 138.76 s\nRemoved dedicated test DB"
    },
    {
      "job_id": "20261212T201610Z_5652d4c2783a_4511-prepush-c04e9823c",
      "name": "4511-prepush-c04e9823c",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 284.544,
      "log": "[local path]",
      "log_excerpt": "tests/e2e/tennis_scene/test_preflight_cli.py .                           [ 76%]\ntests/e2e/development/test_license_documents.py ........................ [ 85%]\n.......                                                                  [ 88%]\ntests/e2e/development/test_readme_layout.py ............................ [ 98%]\n.....                                                                    [100%]\n\n======================= 275 passed in 267.18s (0:04:27) ========================\nPre-push pytest exited 0 in 272.32s\n\nreal\t4m32.486s\nuser\t4m11.158s\nsys\t0m10.982s"
    }
  ]
}
