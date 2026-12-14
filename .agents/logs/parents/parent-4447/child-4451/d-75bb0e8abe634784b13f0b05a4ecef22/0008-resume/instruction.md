## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・PR報告、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261213T140628Z_fa1ad2b6826d_grpo-4451-submit-kl-resume",
      "name": "grpo-4451-submit-kl-resume",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 153.932,
      "log": "[local path]",
      "log_excerpt": "name, memory.total [MiB], memory.used [MiB], utilization.gpu [%]\nNVIDIA A100 80GB PCIe, 81920 MiB, 36657 MiB, 100 %\n3187 PSUSP\n3273 PSUSP\n{\"run_id\":\"20261213T140630Z-42c1\",\"lsf_job_id\":\"4315\",\"drive_record\":\"operations/meiji-ia/grpo-4451/20261213T140630Z-42c1\",\"record_synced_at\":\"2026-12-13T14:08:52Z\",\"compute_root\":\"grpo-4451-resume.qBqfYvGG\"}"
    }
  ]
}
