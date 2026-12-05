## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・CI待ち、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261205T164759Z_a11061305c97_i3585-m2-a1-resume-receipt-fixed",
      "name": "i3585-m2-a1-resume-receipt-fixed",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 558.644,
      "log": "[local path]",
      "log_excerpt": "  \"commit\": \"d6e29b4fedbaf10382e643aa48f4827f0dfdde28\",\n  \"profile_run\": \"20261205T160838Z-3720\",\n  \"drive_path\": \"outputs/event_vlm/sft/m2-a1/profile/20261205T160838Z-3720/resume-reference\",\n  \"checkpoint1_sha256\": \"24166c1e30d43422f82ef04a40e15cfa490120b7866bcbf8ab09b45553f21f43\",\n  \"checkpoint5_sha256\": \"184c7d0711e12b797fba592ad199f3c470c0ccef38fe1cf251fb0e59debf3c03\"\n}\nNVIDIA A100 80GB PCIe, 10 MiB, 81920 MiB, 0 %\n3187 PSUSP other-user\n3273 PSUSP other-user\n{\"run_id\": \"20261205T164821Z-c46e\", \"lsf_job_id\": \"3586\", \"drive_record\": \"operations/meiji-ia/event-vlm-3585/20261205T164821Z-c46e\", \"record_synced_at\": \"2026-12-05T16:49:52Z\"}\n{\"event\": \"training_artifacts_complete\", \"run_id\": \"20261205T164821Z-c46e\", \"lsf_job_id\": \"3586\", \"completed_unix\": 1796489816.479763}\n{\"event\": \"lsf_terminal\", \"run_id\": \"20261205T164821Z-c46e\", \"lsf_job_id\": \"3586\", \"state\": \"completed\", \"reason\": null, \"exit_code\": 0, \"drive_record\": \"operations/meiji-ia/event-vlm-3585/20261205T164821Z-c46e\", \"drive_output\": \"outputs/event_vlm/sft/m2-a1/resume-smoke/20261205T164821Z-c46e\"}"
    }
  ]
}
