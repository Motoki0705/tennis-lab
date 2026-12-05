## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・CI待ち、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261204T115703Z_184460f0bd05_i3506-m4-nonthinking-val848",
      "name": "i3506-m4-nonthinking-val848",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 1957.697,
      "log": "[local path]",
      "log_excerpt": "NVIDIA A100 80GB PCIe, 69469 MiB, 81920 MiB, 51 %\n3542 RUN same-user\n3187 PSUSP other-user\n3273 PSUSP other-user\n{\"run_id\": \"20261204T115706Z-dc28\", \"lsf_job_id\": \"3543\", \"drive_record\": \"operations/meiji-ia/event-vlm-3506/20261204T115706Z-dc28\", \"record_synced_at\": \"2026-12-04T12:08:52Z\"}\n{\"event\": \"evaluation_artifacts_complete\", \"run_id\": \"20261204T115706Z-dc28\", \"lsf_job_id\": \"3543\", \"completed_unix\": 1796387352.629849}\n{\"event\": \"lsf_terminal\", \"run_id\": \"20261204T115706Z-dc28\", \"lsf_job_id\": \"3543\", \"state\": \"completed\", \"reason\": null, \"exit_code\": 0, \"drive_record\": \"operations/meiji-ia/event-vlm-3506/20261204T115706Z-dc28\", \"drive_output\": \"outputs/event_vlm/evaluate/a0-submit-contact-val/nonthinking/20261204T115706Z-dc28\"}"
    }
  ]
}
