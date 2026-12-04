## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・CI待ち、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261204T084330Z_3f3c0a99f341_i3445-bf16-alternate",
      "name": "i3445-bf16-alternate",
      "state": "failed",
      "exit_code": 1,
      "duration_seconds": 5776.832,
      "log": "[local path]",
      "log_excerpt": "2026-12-04T10:19:32+00:00 failed\n, \"utilization_pct\": 0}, {\"compute_pids\": [], \"foreign_pids\": [], \"memory_mib\": 10, \"name\": \"NVIDIA A100 80GB PCIe\", \"power_w\": 46.75, \"utilization_pct\": 0}], \"stage\": \"command\"}}, \"lsf_job_id\": \"3530\", \"reason\": \"command_failed\", \"run_id\": \"20261204T101556Z-bb8e\", \"started_at\": null, \"state\": \"failed\", \"utilization_with_compute_process_pct\": {\"max\": 0.0, \"mean\": 0.0, \"median\": 0.0, \"samples\": 1}}"
    }
  ]
}
