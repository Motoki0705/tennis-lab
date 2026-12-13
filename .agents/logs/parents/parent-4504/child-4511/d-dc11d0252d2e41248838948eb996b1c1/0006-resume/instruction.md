## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・PR報告、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261212T200155Z_bbdd068ff0b9_4511-resume-55d3b4f19",
      "name": "4511-resume-55d3b4f19",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 542.804,
      "log": "[local path]",
      "log_excerpt": "cells 3304 held 2094\nrows {'points': 69, 'match_sequence_points': 69, 'match_sequence_options': 485, 'match_sequence_transitions': 114, 'ball_events': 913, 'serve_attempts': 94}\nstrict.json started\nstrict.json 0 38.51 s\nholds.json started\nholds.json 0 4.99 s\n{'best_estimate': 2094, 'strict': 2777}\nDB state removed\nbest total 239.57 s\nmain=0 best=0\nfilter_differences Counter({'generation': 3304})\n{'main_strict_cells': 3304, 'branch_strict_cells': 3304, 'best_cells': 3304, 'same_generation': False, 'new': 0, 'missing': 0, 'strict_differences': 0, 'by_field': Counter(), 'strict_best_inventory_differences': 0, 'resolved': 683, 'newly_held': 0}"
    }
  ]
}
