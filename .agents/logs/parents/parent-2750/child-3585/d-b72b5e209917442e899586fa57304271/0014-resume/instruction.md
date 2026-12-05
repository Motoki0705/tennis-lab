## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・CI待ち、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261205T155825Z_fb027b3555cb_i3585-m2-a1-speed-profile",
      "name": "i3585-m2-a1-speed-profile",
      "state": "failed",
      "exit_code": 1,
      "duration_seconds": 133.196,
      "log": "[local path]",
      "log_excerpt": "{\"event\": \"lsf_terminal\", \"run_id\": \"20261205T155827Z-aa00\", \"lsf_job_id\": \"3584\", \"state\": \"failed\", \"reason\": \"run_storage_error\", \"exit_code\": 1, \"drive_record\": \"operations/meiji-ia/event-vlm-3585/20261205T155827Z-aa00\", \"drive_output\": \"outputs/event_vlm/sft/m2-a1/profile/20261205T155827Z-aa00\"}"
    }
  ]
}
