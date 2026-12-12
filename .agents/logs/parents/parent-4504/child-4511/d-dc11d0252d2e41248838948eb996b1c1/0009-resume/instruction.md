## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・PR報告、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261212T203956Z_52309df40ef7_4511-combined-671c13cf3",
      "name": "4511-combined-671c13cf3",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 820.665,
      "log": "[local path]",
      "log_excerpt": "rows {'points': 69, 'match_sequence_points': 69, 'match_sequence_options': 485, 'match_sequence_transitions': 114, 'ball_events': 913, 'serve_attempts': 94}\nstrict.json started\nstrict.json 0 49.97 s\nholds.json started\nholds.json 0 11.92 s\n{'best_estimate': 6, 'strict': 2777}\nFingerprint distinct counts (original, without bounce metadata, without either estimate field) {'strict': 1, 'positioning': 1, 'best': 3}\nDB state removed\nbest total 430.82 s\nmain=0 best=0\nfilter_differences Counter({'generation': 3304})\n{'main_strict_cells': 3304, 'branch_strict_cells': 3304, 'best_cells': 3304, 'same_generation': False, 'new': 0, 'missing': 0, 'strict_differences': 0, 'by_field': Counter(), 'strict_best_inventory_differences': 0, 'resolved': 2771, 'newly_held': 0}"
    },
    {
      "job_id": "20261212T203957Z_970262efa737_4511-tests-671c13cf3",
      "name": "4511-tests-671c13cf3",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 240.916,
      "log": "[local path]",
      "log_excerpt": "unit.log started\nunit.log 0 77.65 s\npostgres.log started\npostgres.log 0 152.21 s\nRemoved dedicated test DB"
    },
    {
      "job_id": "20261212T203957Z_4b76ec3ce6b9_4511-prepush-671c13cf3",
      "name": "4511-prepush-671c13cf3",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 269.726,
      "log": "[local path]",
      "log_excerpt": "tests/e2e/tennis_scene/test_preflight_cli.py .                           [ 76%]\ntests/e2e/development/test_license_documents.py ........................ [ 85%]\n.......                                                                  [ 88%]\ntests/e2e/development/test_readme_layout.py ............................ [ 98%]\n.....                                                                    [100%]\n\n======================= 275 passed in 264.53s (0:04:24) ========================\nPre-push pytest exited 0 in 269.13s\n\nreal\t4m29.646s\nuser\t4m9.892s\nsys\t0m9.439s"
    }
  ]
}
