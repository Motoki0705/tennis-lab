## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・CI待ち、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261203T060755Z_152575e7ccc1_c18-major-development",
      "name": "c18-major-development",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 39.279,
      "log": "[local path]",
      "log_excerpt": "Saved outputs/match-sequence/review-development/observed-unknown-match_default.json"
    },
    {
      "job_id": "20261203T060623Z_0d628f4495c7_c18-initial-receipts",
      "name": "c18-initial-receipts",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 53.571,
      "log": "[local path]",
      "log_excerpt": "{\n  \"schema_version\": 1,\n  \"action\": \"upload\",\n  \"rclone_config\": \"[local path]",\n  \"source\": \"[local path]",\n  \"destination\": \"gdrive:tennis_lab/outputs/tennis_scene/evaluate/c18-match-sequence/a74bd093bae2980abc16b16004182471d16d1ea2\",\n  \"status\": \"completed\",\n  \"dry_run\": false,\n  \"verified\": true\n}"
    }
  ]
}
