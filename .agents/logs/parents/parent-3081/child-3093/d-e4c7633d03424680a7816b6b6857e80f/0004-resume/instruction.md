## parent CLI が確認した待機結果

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認し、失敗や取消があれば原因を修正して再実行する。問題がなければ commit・push・CI待ち、または後続jobの登録へ進む。
親の判断が必要なら、理由と必要な判断を返す。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261202T015226Z_491ab4bce03d_meiji-ia-3093-subprocess-running",
      "name": "meiji-ia-3093-subprocess-running",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 479.549,
      "log": "[local path]",
      "log_excerpt": "{\"run_id\":\"20261202T015352Z-6faf\",\"lsf_job_id\":\"3450\",\"drive_record\":\"operations/meiji-ia/train-3093/20261202T015352Z-6faf\",\"record_synced_at\":\"2026-12-02T01:55:05Z\"}\n_at\": \"2026-12-02T01:59:53.376311+00:00\", \"source\": \"drive\", \"state\": \"running\", \"recorded_state\": \"running\", \"reason\": null, \"heartbeat_at\": \"2026-12-02T01:59:41Z\", \"heartbeat_age_seconds\": 45, \"record_synced_at\": \"2026-12-02T01:59:41Z\", \"drive_record\": \"operations/meiji-ia/train-3093/20261202T015352Z-6faf\", \"drive_outputs\": \"outputs/court_detection/train/meiji-ia-recovery/20261202T015352Z-6faf\"}"
    }
  ]
}
