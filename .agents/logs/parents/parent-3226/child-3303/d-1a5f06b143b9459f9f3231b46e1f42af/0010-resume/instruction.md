## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・CI待ち、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261203T163030Z_1a981c9f2951_i3303-external-rss",
      "name": "i3303-external-rss",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 5929.623,
      "log": "[local path]",
      "log_excerpt": "single-A2 {\"wall_s\": 187.95780229900265, \"node_cpu_s_total\": 182.5, \"peak_rss_gib\": 1.8289756774902344, \"external_cpu_s\": 279.59999999999997, \"clip_035_wall_s\": 182.53534232999664}\nfour-C1 start\nfour-C1 {\"wall_s\": 116.57326728399494, \"node_cpu_s_total\": 605.65, \"peak_rss_gib\": 8.343597412109375, \"external_cpu_s\": 174.79000000000002, \"clip_035_wall_s\": 110.39741200499702}\nfour-A1 start\nfour-A1 {\"wall_s\": 197.18690927801072, \"node_cpu_s_total\": 509.33000000000004, \"peak_rss_gib\": 4.403923034667969, \"external_cpu_s\": 363.63000000000005, \"clip_035_wall_s\": 190.4353156540019}\nfour-A2 start\nfour-A2 {\"wall_s\": 191.13646834201063, \"node_cpu_s_total\": 493.54999999999995, \"peak_rss_gib\": 4.108493804931641, \"external_cpu_s\": 302.9699999999999, \"clip_035_wall_s\": 184.93571492101182}\nfour-C2 start\nfour-C2 {\"wall_s\": 123.45827252499294, \"node_cpu_s_total\": 645.1400000000001, \"peak_rss_gib\": 8.277034759521484, \"external_cpu_s\": 317.46000000000004, \"clip_035_wall_s\": 117.18138388398802}\n#3300 four-worker baseline {\"wall_s\": 4869.006173432531, \"path_s\": 1312.5969773617749, \"main_s\": 4855.827695909271, \"cpu_s\": 1347.8000820938541, \"external_stage_wall_s\": 179.34067445099936, \"conserved_total_s\": 6203.627778003125}\n411206}, {\"a\": 2, \"c\": 1, \"makespan_A_s\": 4899.323863932673, \"makespan_C_s\": 4880.89948687567, \"savings_s\": 18.424377057002857, \"savings_fraction\": 0.003760595863571604}, {\"a\": 2, \"c\": 2, \"makespan_A_s\": 4899.323863932673, \"makespan_C_s\": 4886.171660865671, \"savings_s\": 13.15220306700212, \"savings_fraction\": 0.0026844934999755016}], \"peak_rss_gib\": {\"A\": 4.403923034667969, \"C\": 8.343597412109375}}\nEight trials, byte parity, and fixed #3300 scheduling replay complete"
    }
  ]
}
