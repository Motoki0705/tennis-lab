## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・PR報告、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261211T132636Z_ebc81baf4dbc_rl-readiness-4370-batch2",
      "name": "rl-readiness-4370-batch2",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 3610.613,
      "log": "[local path]",
      "log_excerpt": "  \"schema_version\": 1,\n  \"action\": \"download\",\n  \"rclone_config\": \"[local path]",\n  \"source\": \"gdrive:tennis_lab/outputs/event_vlm/rl-readiness/pilot-m2-batch2/20261211T132346Z-ee32/entropy/entropy.jsonl\",\n  \"destination\": \"[local path]",\n  \"status\": \"completed\",\n  \"dry_run\": false,\n  \"verified\": true\n}\n{\"equal\": {\"total\": 7168, \"equal_token_ids\": 177, \"equal_text\": 177, \"equal_finish_reason\": 6779}, \"phase_seconds\": {\"baseline\": {\"generation\": 2174.5, \"entropy\": 1272.66, \"scoring\": 22.34}, \"optimized\": {\"generation\": 1701.3533175420016, \"entropy\": 1137.1918392609805, \"scoring\": 10.409840640844777}}, \"disjoint_bootstrap_intervals\": []}\n{\"paired_pass64\": {\"delta\": -0.008928571428571425, \"ci95\": [-0.042377389109267936, 0.018867924528301883], \"draws\": 2000}, \"paired_nonzero_intervals\": []}\nVerified LSF 4302 records: [local path]"
    },
    {
      "job_id": "20261211T132531Z_191d95124d85_rl-readiness-4370-verify-repro-path",
      "name": "rl-readiness-4370-verify-repro-path",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 248.788,
      "log": "[local path]",
      "log_excerpt": "959 nodes (898 run, 61 group) in ./knowledge/nodes — 0 error(s), 0 warning(s)."
    }
  ]
}
