## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・CI待ち、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261205T124851Z_bf157e6776cb_i3585-a0-m2-gates-eval-3585",
      "name": "i3585-a0-m2-gates-eval-3585",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 818.65,
      "log": "[local path]",
      "log_excerpt": "3187 PSUSP other-user\n3273 PSUSP other-user\n{\"run_id\": \"20261205T124853Z-61cf\", \"lsf_job_id\": \"3578\", \"drive_record\": \"operations/meiji-ia/event-vlm-3585/20261205T124853Z-61cf\", \"record_synced_at\": null}\n{\"event\": \"evaluation_artifacts_complete\", \"run_id\": \"20261205T124853Z-61cf\", \"lsf_job_id\": \"3578\", \"completed_unix\": 1796475344.931748}\n{\"event\": \"lsf_terminal\", \"run_id\": \"20261205T124853Z-61cf\", \"lsf_job_id\": \"3578\", \"state\": \"completed\", \"reason\": null, \"exit_code\": 0, \"drive_record\": \"operations/meiji-ia/event-vlm-3585/20261205T124853Z-61cf\", \"drive_output\": \"outputs/event_vlm/evaluate/a0-m2-submit-contact-val/smoke-nonthinking/20261205T124853Z-61cf\"}\nNVIDIA A100 80GB PCIe, 10 MiB, 81920 MiB, 0 %\n3578 RUN same-user\n3187 PSUSP other-user\n3273 PSUSP other-user\n{\"run_id\": \"20261205T125616Z-aa52\", \"lsf_job_id\": \"3579\", \"drive_record\": \"operations/meiji-ia/event-vlm-3585/20261205T125616Z-aa52\", \"record_synced_at\": \"2026-12-05T12:57:40Z\"}\n{\"event\": \"evaluation_artifacts_complete\", \"run_id\": \"20261205T125616Z-aa52\", \"lsf_job_id\": \"3579\", \"completed_unix\": 1796475722.412824}\n{\"event\": \"lsf_terminal\", \"run_id\": \"20261205T125616Z-aa52\", \"lsf_job_id\": \"3579\", \"state\": \"completed\", \"reason\": null, \"exit_code\": 0, \"drive_record\": \"operations/meiji-ia/event-vlm-3585/20261205T125616Z-aa52\", \"drive_output\": \"outputs/event_vlm/evaluate/a0-m2-submit-contact-val/smoke-thinking/20261205T125616Z-aa52\"}"
    }
  ]
}
