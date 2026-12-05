## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・CI待ち、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261204T113240Z_bb463b7c29cd_i3506-m4-gates",
      "name": "i3506-m4-gates",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 1227.195,
      "log": "[local path]",
      "log_excerpt": "3273 PSUSP other-user\n{\"run_id\": \"20261204T113242Z-099d\", \"lsf_job_id\": \"3538\", \"drive_record\": \"operations/meiji-ia/event-vlm-3506/20261204T113242Z-099d\", \"record_synced_at\": \"2026-12-04T11:34:39Z\"}\nNVIDIA A100 80GB PCIe, 69245 MiB, 81920 MiB, 16 %\n3536 RUN same-user\n3187 PSUSP other-user\n3273 PSUSP other-user\n3538 PEND same-user\n{\"run_id\": \"20261204T113450Z-5353\", \"lsf_job_id\": \"3540\", \"drive_record\": \"operations/meiji-ia/event-vlm-3506/20261204T113450Z-5353\", \"record_synced_at\": \"2026-12-04T11:35:39Z\"}\n{\"event\": \"evaluation_artifacts_complete\", \"run_id\": \"20261204T113242Z-099d\", \"lsf_job_id\": \"3538\", \"completed_unix\": 1796384576.605021}\n{\"event\": \"lsf_terminal\", \"run_id\": \"20261204T113242Z-099d\", \"lsf_job_id\": \"3538\", \"state\": \"completed\", \"reason\": null, \"exit_code\": 0, \"drive_record\": \"operations/meiji-ia/event-vlm-3506/20261204T113242Z-099d\", \"drive_output\": \"outputs/event_vlm/evaluate/a0-submit-contact-val/smoke-nonthinking/20261204T113242Z-099d\"}\n{\"event\": \"evaluation_artifacts_complete\", \"run_id\": \"20261204T113450Z-5353\", \"lsf_job_id\": \"3540\", \"completed_unix\": 1796385156.730033}\n{\"event\": \"lsf_terminal\", \"run_id\": \"20261204T113450Z-5353\", \"lsf_job_id\": \"3540\", \"state\": \"completed\", \"reason\": null, \"exit_code\": 0, \"drive_record\": \"operations/meiji-ia/event-vlm-3506/20261204T113450Z-5353\", \"drive_output\": \"outputs/event_vlm/evaluate/a0-submit-contact-val/smoke-thinking/20261204T113450Z-5353\"}"
    }
  ]
}
