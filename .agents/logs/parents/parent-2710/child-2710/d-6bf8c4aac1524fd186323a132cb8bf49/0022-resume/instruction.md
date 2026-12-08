## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・CI待ち、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261204T145948Z_8cee534d3acc_i2710-w2-lsf-pilots",
      "name": "i2710-w2-lsf-pilots",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 8416.791,
      "log": "[local path]",
      "log_excerpt": "ended(3552) && ended(3553): Wait condition satisfied\n3552 DONE Dec  5 02:13 Dec  5 02:17 L -\n3553 RUN Dec  5 02:17 Dec  5 03:17 L -\nce\": \"NVIDIA A100 80GB PCIe\", \"foreign_process_detections\": 0, \"peak_memory_mib\": 511}, \"drive_record\": \"operations/meiji-ia/[private identifier][local path]", \"record_synced_at\": \"2026-12-04T17:16:52Z\", \"outputs\": {\"drive_path\": \"outputs/court_detection/weather-sun-ablation-v1/w2-a100-production-pilot-rain/20261204T145217Z-5f35\", \"last_saved_at\": \"2026-12-04T17:16:56Z\"}}\ne\": \"NVIDIA A100 80GB PCIe\", \"foreign_process_detections\": 0, \"peak_memory_mib\": 76301}, \"drive_record\": \"operations/meiji-ia/[private identifier][local path]", \"record_synced_at\": \"2026-12-04T17:19:55Z\", \"outputs\": {\"drive_path\": \"outputs/court_detection/weather-sun-ablation-v1/w2-a100-production-pilot-fog/20261204T145446Z-551e\", \"last_saved_at\": \"2026-12-04T17:19:59Z\"}}"
    }
  ]
}
