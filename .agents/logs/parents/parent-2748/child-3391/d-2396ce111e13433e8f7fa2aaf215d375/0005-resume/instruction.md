## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・CI待ち、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261203T133533Z_f93de6842c59_i3391-final",
      "name": "i3391-final",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 2628.443,
      "log": "[local path]",
      "log_excerpt": "Starting merge_gap_control-1-42\n{\"condition\": \"merge_gap_control-1-42\", \"arcs\": 4681480, \"cpu_seconds\": 26.379255908, \"peak_rss_kib\": 1528556, \"phase\": \"scoring\", \"states\": 50336, \"wall_seconds\": 26.392075803974876}\nStarting merge_gap_control-1-43\n{\"condition\": \"merge_gap_control-1-43\", \"arcs\": 4695720, \"cpu_seconds\": 26.618992035999998, \"peak_rss_kib\": 1530092, \"phase\": \"scoring\", \"states\": 50952, \"wall_seconds\": 26.6290502580232}\nStarting merge_gap_control-1-44\n{\"condition\": \"merge_gap_control-1-44\", \"arcs\": 4698808, \"cpu_seconds\": 26.593003656, \"peak_rss_kib\": 1530376, \"phase\": \"scoring\", \"states\": 50416, \"wall_seconds\": 26.622348684002645}\nStarting merge_gap_control-2-42\n{\"condition\": \"merge_gap_control-2-42\", \"arcs\": 4741216, \"cpu_seconds\": 26.743893983999996, \"peak_rss_kib\": 1536332, \"phase\": \"scoring\", \"states\": 50520, \"wall_seconds\": 26.781318836990977}\nStarting merge_gap_control-2-43\n{\"condition\": \"merge_gap_control-2-43\", \"arcs\": 4780952, \"cpu_seconds\": 26.334509611999998, \"peak_rss_kib\": 1542472, \"phase\": \"scoring\", \"states\": 51432, \"wall_seconds\": 26.340681264002342}\nStarting merge_gap_control-2-44\n{\"condition\": \"merge_gap_control-2-44\", \"arcs\": 4698808, \"cpu_seconds\": 26.579197110000003, \"peak_rss_kib\": 1530584, \"phase\": \"scoring\", \"states\": 50416, \"wall_seconds\": 26.584913878992666}"
    }
  ]
}
