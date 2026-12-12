## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・PR報告、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261212T115911Z_9523ff52ffc2_issue-4452-submit-evaluations",
      "name": "issue-4452-submit-evaluations",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 679.1,
      "log": "[local path]",
      "log_excerpt": "{\"run_id\":\"20261212T120530Z-0cd2\",\"lsf_job_id\":\"4310\",\"drive_record\":\"operations/meiji-ia/rl-pre-4452/20261212T120530Z-0cd2\",\"record_synced_at\":\"2026-12-12T12:07:55Z\",\"label\":\"db-qa-sampled\",\"outputs\":\"outputs/event_vlm/eval/rl-pre-4452/db-qa-sampled/20261212T120530Z-0cd2\",\"git_commit\":\"6138841b0954b2be9387035153ed1c15ce28776d\"}\nindex, name, memory.used [MiB], memory.total [MiB]\n0, NVIDIA A100 80GB PCIe, 58705 MiB, 81920 MiB\nJOBID STAT QUEUE JOB_NAME\n4306 RUN gpu tl-20261212T111036Z-81e4\n3187 PSUSP gpu reface-nodfd-20261119\n3273 PSUSP gpu reface-nodfd-eval98\n4307 PEND gpu tl-20261212T115515Z-5c69\n4308 PEND gpu tl-20261212T120032Z-bd48\n4309 PEND gpu tl-20261212T120302Z-176f\n4310 PEND gpu tl-20261212T120530Z-0cd2\n{\"run_id\":\"20261212T120803Z-e326\",\"lsf_job_id\":\"4311\",\"drive_record\":\"operations/meiji-ia/rl-pre-4452/20261212T120803Z-e326\",\"record_synced_at\":\"2026-12-12T12:10:23Z\",\"label\":\"readiness-pilot\",\"outputs\":\"outputs/event_vlm/rl-readiness/pilot-rl-pre-4452-v2/20261212T120803Z-e326\",\"git_commit\":\"6138841b0954b2be9387035153ed1c15ce28776d\"}"
    }
  ]
}
