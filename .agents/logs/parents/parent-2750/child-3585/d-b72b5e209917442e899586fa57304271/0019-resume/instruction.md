## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・CI待ち、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261205T192753Z_2043d6ab5110_i3585-m2-a1-merge-epochs",
      "name": "i3585-m2-a1-merge-epochs",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 569.396,
      "log": "[local path]",
      "log_excerpt": "      \"model\": \"[local path]",\n      \"model_files_sha256\": \"14571772bb204c49edf87986a19ddafbdf4b530bec1dc9e7db9a7ea83cc2dcf7\",\n      \"seconds\": 140\n    }\n  ],\n  \"examples\": 3349,\n  \"lsf_job_id\": \"3588\",\n  \"merge_and_hash_seconds\": 540,\n  \"model\": \"M2\",\n  \"training_drive_verified\": \"gdrive:tennis_lab/outputs/event_vlm/sft/m2-a1/production/20261205T170133Z-a3d1/training\",\n  \"training_run\": \"20261205T170133Z-a3d1\"\n}"
    }
  ]
}
