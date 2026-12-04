## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・CI待ち、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261204T033935Z_c8d8a1e4c429_meiji-3474-smoke-py311",
      "name": "meiji-3474-smoke-py311",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 3116.894,
      "log": "[local path]",
      "log_excerpt": "{\"run_id\": \"20261204T033956Z-27fe\", \"lsf_job_id\": \"3503\", \"drive_record\": \"operations/meiji-ia/event-vlm-3474/20261204T033956Z-27fe\", \"record_synced_at\": \"2026-12-04T03:43:59Z\"}\nrun 20261204T033956Z-27fe, LSF 3503: submitted\nrun 20261204T033956Z-27fe, LSF 3503: running\nrun 20261204T033956Z-27fe, LSF 3503: completed\n, \"memory_mib\": 10, \"utilization_pct\": 0, \"power_w\": 48.02, \"compute_pids\": [], \"foreign_pids\": []}, {\"name\": \"NVIDIA A100 80GB PCIe\", \"memory_mib\": 10, \"utilization_pct\": 0, \"power_w\": 47.92, \"compute_pids\": [], \"foreign_pids\": []}], \"blocked_by\": []}, \"device\": \"NVIDIA A100 80GB PCIe\", \"foreign_process_detections\": 0, \"peak_memory_mib\": 62061}, \"head\": \"35fe95529db7c31462418cdcbab268bacdcda430\"}"
    }
  ]
}
