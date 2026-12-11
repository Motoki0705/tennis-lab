## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・PR報告、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261211T094549Z_1e4bff6170ef_issue4335-kv-verify-and-smoke",
      "name": "issue4335-kv-verify-and-smoke",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 678.704,
      "log": "[local path]",
      "log_excerpt": "JOBID STAT QUEUE RUN_TIME\n3187 PSUSP gpu 0 second(s)\n3273 PSUSP gpu 0 second(s)\n{\"run_id\": \"20261211T095159Z-8ba0\", \"lsf_job_id\": \"4294\", \"drive_record\": \"operations/meiji-ia/rl-readiness-4335/20261211T095159Z-8ba0\", \"record_synced_at\": \"2026-12-11T09:54:24Z\"}\npreflight\nrunning\nrunning\nrunning\nrunning\nrunning\ncompleted\n_pids\": []}], \"blocked_by\": []}, \"device\": \"NVIDIA A100 80GB PCIe\", \"foreign_process_detections\": 0, \"peak_memory_mib\": 19425}, \"drive_record\": \"operations/meiji-ia/rl-readiness-4335/20261211T095159Z-8ba0\", \"drive_outputs\": \"outputs/event_vlm/eval/rl-readiness-4335-smoke/20261211T095159Z-8ba0\", \"tasks\": {\"a1\": 16, \"db_qa\": 16}, \"finish_reasons\": {\"length\": 29, \"stop\": 3}, \"prompt_digest_count\": 4}"
    }
  ]
}
