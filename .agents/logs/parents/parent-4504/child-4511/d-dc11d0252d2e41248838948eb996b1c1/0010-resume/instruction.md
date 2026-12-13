## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・PR報告、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261212T210059Z_a92a07aa67e4_4511-reply-11968764e",
      "name": "4511-reply-11968764e",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 266.772,
      "log": "[local path]",
      "log_excerpt": "holds.json started\nholds.json 0 4.82 s\n{'best_estimate': 0, 'strict': 2777}\nFingerprint distinct counts (original, without bounce metadata, without either estimate field) {'strict': 1, 'positioning': 1, 'best': 3}\nDB state removed\nbest total 244.85 s\nfilter_differences Counter({'generation': 3304})\n{'main_strict_cells': 3304, 'branch_strict_cells': 3304, 'best_cells': 3304, 'same_generation': False, 'new': 0, 'missing': 0, 'strict_differences': 0, 'by_field': Counter(), 'strict_best_inventory_differences': 0, 'resolved': 2777, 'newly_held': 0}\nremaining {}\nreply over line [64, 362, 556, 640, 858, 886]\ndisputed landing exclusions [64, 362, 556, 640, 858, 886]\npoint 46 double fault False"
    },
    {
      "job_id": "20261212T210059Z_b06bf803550a_4511-tests-11968764e",
      "name": "4511-tests-11968764e",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 225.689,
      "log": "[local path]",
      "log_excerpt": "unit.log started\nunit.log 0 69.69 s\npostgres.log started\npostgres.log 0 146.13 s\nRemoved dedicated test DB"
    },
    {
      "job_id": "20261212T210100Z_3edb6bbaceb1_4511-prepush-11968764e",
      "name": "4511-prepush-11968764e",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 258.506,
      "log": "[local path]",
      "log_excerpt": "tests/e2e/tennis_scene/test_preflight_cli.py .                           [ 76%]\ntests/e2e/development/test_license_documents.py ........................ [ 85%]\n.......                                                                  [ 88%]\ntests/e2e/development/test_readme_layout.py ............................ [ 98%]\n.....                                                                    [100%]\n\n======================= 275 passed in 253.49s (0:04:13) ========================\nPre-push pytest exited 0 in 258.30s\n\nreal\t4m18.478s\nuser\t4m1.923s\nsys\t0m9.730s"
    }
  ]
}
