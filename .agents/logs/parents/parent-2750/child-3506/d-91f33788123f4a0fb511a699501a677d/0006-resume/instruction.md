## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・CI待ち、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261204T144952Z_42f0a8679f32_i3506-watch-lsf3546",
      "name": "i3506-watch-lsf3546",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 7389.987,
      "log": "[local path]",
      "log_excerpt": "{\"event\": \"evaluation_artifacts_complete\", \"run_id\": \"20261204T123158Z-1c20\", \"lsf_job_id\": \"3546\", \"completed_unix\": 1796403152.246736}\n{\"event\": \"lsf_terminal\", \"run_id\": \"20261204T123158Z-1c20\", \"lsf_job_id\": \"3546\", \"state\": \"completed\", \"reason\": null, \"exit_code\": 0, \"drive_record\": \"operations/meiji-ia/event-vlm-3506/20261204T123158Z-1c20\", \"drive_output\": \"outputs/event_vlm/evaluate/a0-submit-contact-val/thinking/20261204T123158Z-1c20\"}"
    }
  ]
}
