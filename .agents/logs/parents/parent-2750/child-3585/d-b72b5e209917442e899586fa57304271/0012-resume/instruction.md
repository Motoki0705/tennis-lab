## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・CI待ち、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261205T141020Z_2eb6af39e891_i3585-a0-m2-val-thinking",
      "name": "i3585-a0-m2-val-thinking",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 3959.987,
      "log": "[local path]",
      "log_excerpt": "NVIDIA A100 80GB PCIe, 10 MiB, 81920 MiB, 0 %\n3187 PSUSP other-user\n3273 PSUSP other-user\n{\"run_id\": \"20261205T141021Z-1aa6\", \"lsf_job_id\": \"3582\", \"drive_record\": \"operations/meiji-ia/event-vlm-3585/20261205T141021Z-1aa6\", \"record_synced_at\": \"2026-12-05T14:11:46Z\"}\n{\"event\": \"evaluation_artifacts_complete\", \"run_id\": \"20261205T141021Z-1aa6\", \"lsf_job_id\": \"3582\", \"completed_unix\": 1796483745.39224}\n{\"event\": \"lsf_terminal\", \"run_id\": \"20261205T141021Z-1aa6\", \"lsf_job_id\": \"3582\", \"state\": \"completed\", \"reason\": null, \"exit_code\": 0, \"drive_record\": \"operations/meiji-ia/event-vlm-3585/20261205T141021Z-1aa6\", \"drive_output\": \"outputs/event_vlm/evaluate/a0-m2-submit-contact-val/thinking/20261205T141021Z-1aa6\"}"
    }
  ]
}
