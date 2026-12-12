## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・PR報告、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261212T111031Z_10555ba711b7_grpo-4451-lsf-pilot",
      "name": "grpo-4451-lsf-pilot",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 3622.081,
      "log": "[local path]",
      "log_excerpt": "3273 PSUSP\n{\"run_id\":\"20261212T111036Z-81e4\",\"lsf_job_id\":\"4306\",\"drive_record\":\"operations/meiji-ia/grpo-4451/20261212T111036Z-81e4\",\"record_synced_at\":\"2026-12-12T11:13:02Z\",\"compute_root\":\"rl-readiness-4335-40aac46b6279\"}\n{\"run_id\": \"20261212T111036Z-81e4\", \"lsf_job_id\": \"4306\", \"lsf\": \"RUN\", \"drive_state\": \"submitted\"}\n{\"run_id\": \"20261212T111036Z-81e4\", \"lsf_job_id\": \"4306\", \"lsf\": \"RUN\", \"drive_state\": \"running\"}\n{\"run_id\": \"20261212T111036Z-81e4\", \"lsf_job_id\": \"4306\", \"lsf\": \"RUN\", \"drive_state\": null}\n{\"run_id\": \"20261212T111036Z-81e4\", \"lsf_job_id\": \"4306\", \"lsf\": null, \"drive_state\": null}\n{\"run_id\": \"20261212T111036Z-81e4\", \"lsf_job_id\": \"4306\", \"lsf\": \"RUN\", \"drive_state\": null}\n{\"run_id\": \"20261212T111036Z-81e4\", \"lsf_job_id\": \"4306\", \"lsf\": null, \"drive_state\": null}\n{\"run_id\": \"20261212T111036Z-81e4\", \"lsf_job_id\": \"4306\", \"lsf\": \"RUN\", \"drive_state\": null}\n{\"run_id\": \"20261212T111036Z-81e4\", \"lsf_job_id\": \"4306\", \"lsf\": null, \"drive_state\": null}\n{\"run_id\": \"20261212T111036Z-81e4\", \"lsf_job_id\": \"4306\", \"lsf\": \"RUN\", \"drive_state\": \"running\"}\n{\"run_id\": \"20261212T111036Z-81e4\", \"lsf_job_id\": \"4306\", \"lsf\": \"DONE\", \"drive_state\": \"completed\"}"
    }
  ]
}
