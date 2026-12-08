## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・CI待ち、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261204T141122Z_6e37fbedea60_i2710-w2-production-sds-transfer",
      "name": "i2710-w2-production-sds-transfer",
      "state": "failed",
      "exit_code": 255,
      "duration_seconds": 1119.379,
      "log": "[local path]",
      "log_excerpt": "}\n{\n  \"schema_version\": 1,\n  \"action\": \"upload\",\n  \"rclone_config\": \"[local path]",\n  \"source\": \"[local path]",\n  \"destination\": \"gdrive:tennis_lab/data/court_detection/weather-sun-ablation-v1/w2-sds-production-e8000eaabc33.files.json\",\n  \"status\": \"completed\",\n  \"dry_run\": false,\n  \"verified\": true\n}\nssh: Could not resolve hostname isc-iasrv.isc.meiji.ac.jp: No address associated with hostname"
    }
  ]
}
