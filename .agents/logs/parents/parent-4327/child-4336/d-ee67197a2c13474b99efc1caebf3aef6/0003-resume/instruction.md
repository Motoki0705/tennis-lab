## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・PR報告、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261211T091339Z_1e3af80b09b7_entropy-4336-smoke-4289",
      "name": "entropy-4336-smoke-4289",
      "state": "failed",
      "exit_code": 1,
      "duration_seconds": 36.765,
      "log": "[local path]",
      "log_excerpt": "0, \"utilization_pct\": 0, \"power_w\": 49.95, \"compute_pids\": [], \"foreign_pids\": []}], \"blocked_by\": []}, \"device\": \"NVIDIA A100 80GB PCIe\", \"foreign_process_detections\": 0, \"peak_memory_mib\": 10}, \"drive_record\": \"operations/meiji-ia/rl-readiness-4336/20261211T091026Z-7f14\", \"outputs\": {\"drive_path\": \"outputs/event_vlm/rl-readiness/token-entropy-smoke/20261211T091026Z-7f14\", \"last_saved_at\": null}}\nTraceback (most recent call last):\n    raise ValueError(\nValueError: DB QA bundle is missing the v2 record contract. Repack with pack-bundle"
    }
  ]
}
