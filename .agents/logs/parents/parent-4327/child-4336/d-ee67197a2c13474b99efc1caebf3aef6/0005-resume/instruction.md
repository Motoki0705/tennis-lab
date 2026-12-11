## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・PR報告、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261211T093016Z_82fb22c3cc3b_entropy-4336-retry-smoke",
      "name": "entropy-4336-retry-smoke",
      "state": "failed",
      "exit_code": 1,
      "duration_seconds": 344.49,
      "log": "[local path]",
      "log_excerpt": "\"utilization_pct\": 0, \"power_w\": 49.76, \"compute_pids\": [], \"foreign_pids\": []}], \"blocked_by\": []}, \"device\": \"NVIDIA A100 80GB PCIe\", \"foreign_process_detections\": 0, \"peak_memory_mib\": 11967}, \"drive_record\": \"operations/meiji-ia/rl-readiness-4336/20261211T093018Z-9e3f\", \"outputs\": {\"drive_path\": \"outputs/event_vlm/rl-readiness/token-entropy-smoke/20261211T093018Z-9e3f\", \"last_saved_at\": null}}\n    raise RuntimeError(\nRuntimeError: Engine core initialization failed. See root cause above. Failed core proc(s): {}"
    }
  ]
}
