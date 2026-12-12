## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・PR報告、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261212T121156Z_dac0b047f908_issue-4452-gpu-evaluation-wait",
      "name": "issue-4452-gpu-evaluation-wait",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 19576.357,
      "log": "[local path]",
      "log_excerpt": "ended(4308): Wait condition satisfied\n4308 RUN - 1167 second(s)\n{\"label\":\"db-qa-greedy\",\"lsf_job_id\":\"4308\",\"run_id\":\"20261212T120032Z-bd48\",\"state\":\"completed\",\"reason\":null,\"exit_code\":0,\"outputs\":{\"drive_path\":\"outputs/event_vlm/eval/rl-pre-4452/db-qa-greedy/20261212T120032Z-bd48\",\"last_saved_at\":\"2026-12-12T13:07:53Z\"}}\nended(4309): Wait condition satisfied\n4309 RUN - 5132 second(s)\n{\"label\":\"a1-sampled\",\"lsf_job_id\":\"4309\",\"run_id\":\"20261212T120302Z-176f\",\"state\":\"completed\",\"reason\":null,\"exit_code\":0,\"outputs\":{\"drive_path\":\"outputs/event_vlm/eval/rl-pre-4452/a1-sampled/20261212T120302Z-176f\",\"last_saved_at\":\"2026-12-12T14:33:39Z\"}}\nended(4310): Wait condition satisfied\n4310 RUN - 3173 second(s)\n{\"label\":\"db-qa-sampled\",\"lsf_job_id\":\"4310\",\"run_id\":\"20261212T120530Z-0cd2\",\"state\":\"completed\",\"reason\":null,\"exit_code\":0,\"outputs\":{\"drive_path\":\"outputs/event_vlm/eval/rl-pre-4452/db-qa-sampled/20261212T120530Z-0cd2\",\"last_saved_at\":\"2026-12-12T15:26:49Z\"}}\nended(4311): Wait condition satisfied\n4311 RUN - 7532 second(s)\n{\"label\":\"readiness-pilot\",\"lsf_job_id\":\"4311\",\"run_id\":\"20261212T120803Z-e326\",\"state\":\"completed\",\"reason\":null,\"exit_code\":0,\"outputs\":{\"drive_path\":\"outputs/event_vlm/rl-readiness/pilot-rl-pre-4452-v2/20261212T120803Z-e326\",\"last_saved_at\":\"2026-12-12T17:32:37Z\"}}"
    }
  ]
}
