## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・CI待ち、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261204T000644Z_8f6068390b1b_i3304-spans",
      "name": "i3304-spans",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 23.97,
      "log": "[local path]",
      "log_excerpt": "standard 1712091 events\nmultiview-run 50677 events\noutputs/i3304-retry/span-decomposition.json"
    },
    {
      "job_id": "20261204T000456Z_84d0c8bb097c_i3304-artifacts",
      "name": "i3304-artifacts",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 188.705,
      "log": "[local path]",
      "log_excerpt": "    \"after\": {\n      \"ball_events_provenance_code_commit\": 7,\n      \"solver_final_solve_wall_seconds\": 63,\n      \"solver_work_wall_seconds\": 63\n    },\n    \"before\": {\n      \"ball_events_provenance_code_commit\": 7,\n      \"solver_final_solve_wall_seconds\": 63,\n      \"solver_work_wall_seconds\": 63\n    }\n  }\n}"
    }
  ]
}
