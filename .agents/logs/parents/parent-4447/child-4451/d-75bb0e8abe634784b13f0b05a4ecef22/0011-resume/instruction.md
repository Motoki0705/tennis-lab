## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・PR報告、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261214T115920Z_e494bb0f2459_grpo-4451-lsf-4350-watch",
      "name": "grpo-4451-lsf-4350-watch",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 16522.606,
      "log": "[local path]",
      "log_excerpt": "{\"run_id\": \"20261214T115528Z-64f7\", \"lsf_job_id\": \"4350\", \"lsf\": \"RUN\", \"drive_state\": \"running\"}\n{\"run_id\": \"20261214T115528Z-64f7\", \"lsf_job_id\": \"4350\", \"lsf\": null, \"drive_state\": \"running\"}\n{\"run_id\": \"20261214T115528Z-64f7\", \"lsf_job_id\": \"4350\", \"lsf\": null, \"drive_state\": \"completed\"}"
    }
  ]
}
