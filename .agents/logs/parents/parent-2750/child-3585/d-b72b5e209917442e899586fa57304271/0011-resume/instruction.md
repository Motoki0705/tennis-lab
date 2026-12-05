## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・CI待ち、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261205T135737Z_a9aee9a4f908_i3585-a0-m2-val-nonthinking",
      "name": "i3585-a0-m2-val-nonthinking",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 494.911,
      "log": "[local path]",
      "log_excerpt": "NVIDIA A100 80GB PCIe, 10 MiB, 81920 MiB, 0 %\n3187 PSUSP other-user\n3273 PSUSP other-user\n{\"run_id\": \"20261205T135738Z-2a21\", \"lsf_job_id\": \"3581\", \"drive_record\": \"operations/meiji-ia/event-vlm-3585/20261205T135738Z-2a21\", \"record_synced_at\": \"2026-12-05T13:59:03Z\"}\n{\"event\": \"evaluation_artifacts_complete\", \"run_id\": \"20261205T135738Z-2a21\", \"lsf_job_id\": \"3581\", \"completed_unix\": 1796479520.485587}\n{\"event\": \"lsf_terminal\", \"run_id\": \"20261205T135738Z-2a21\", \"lsf_job_id\": \"3581\", \"state\": \"completed\", \"reason\": null, \"exit_code\": 0, \"drive_record\": \"operations/meiji-ia/event-vlm-3585/20261205T135738Z-2a21\", \"drive_output\": \"outputs/event_vlm/evaluate/a0-m2-submit-contact-val/nonthinking/20261205T135738Z-2a21\"}"
    }
  ]
}
