## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・PR報告、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261213T142725Z_b21fa1c7994c_grpo-4451-retry-after-gpu-idle",
      "name": "grpo-4451-retry-after-gpu-idle",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 77436.72,
      "log": "[local path]",
      "log_excerpt": "ssh: Could not resolve hostname isc-iasrv.isc.meiji.ac.jp: No address associated with hostname\nssh: Could not resolve hostname isc-iasrv.isc.meiji.ac.jp: No address associated with hostname\nssh: Could not resolve hostname isc-iasrv.isc.meiji.ac.jp: No address associated with hostname\nssh: Could not resolve hostname isc-iasrv.isc.meiji.ac.jp: No address associated with hostname\nssh: Could not resolve hostname isc-iasrv.isc.meiji.ac.jp: No address associated with hostname\nssh: Could not resolve hostname isc-iasrv.isc.meiji.ac.jp: No address associated with hostname\nGPU became idle at 2026-12-14T11:55:22Z (10, 0 MiB, percent utilization).\nname, memory.total [MiB], memory.used [MiB], utilization.gpu [%]\nNVIDIA A100 80GB PCIe, 81920 MiB, 10 MiB, 0 %\n3187 PSUSP\n3273 PSUSP\n{\"run_id\":\"20261214T115528Z-64f7\",\"lsf_job_id\":\"4350\",\"drive_record\":\"operations/meiji-ia/grpo-4451/20261214T115528Z-64f7\",\"record_synced_at\":\"2026-12-14T11:57:51Z\",\"compute_root\":\"grpo-4451-resume.qBqfYvGG\"}"
    }
  ]
}
