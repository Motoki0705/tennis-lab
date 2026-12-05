## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・CI待ち、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261204T145046Z_3f5a05f66181_m5-3478-thinking-tool-b4-read",
      "name": "m5-3478-thinking-tool-b4-read",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 8550.201,
      "log": "[local path]",
      "log_excerpt": "{\"run_id\":\"20261204T132758Z-1d06\",\"lsf_job_id\":\"3549\",\"state\":\"failed\",\"exit_code\":1,\"reason\":\"command_failed\",\"head\":\"7d5892f6dc30ad50e3e32a10fe5286a7e573c0e4\",\"ended_at\":\"2026-12-04T17:13:12Z\",\"outputs\":{\"drive_path\":\"outputs/event_vlm/evaluate/a0-qwen4-64/20261204T132758Z-1d06\",\"last_saved_at\":null}}"
    }
  ]
}
