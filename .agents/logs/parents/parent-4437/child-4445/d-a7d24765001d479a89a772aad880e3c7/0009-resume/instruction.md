## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・PR報告、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261212T193012Z_cb5836de3066_i4445-postmerge-dataset-verify",
      "name": "i4445-postmerge-dataset-verify",
      "state": "failed",
      "exit_code": 1,
      "duration_seconds": 1646.916,
      "log": "[local path]",
      "log_excerpt": "user\t0m12.741s\nsys\t0m6.007s\n{\"dataset\": \"meiji\", \"digest\": \"d05b23362a95ee9e5f8fc18bd8a9822200820d1d5a9edd3a1c817b5fb55b3332\", \"files\": 1538, \"camera_clips\": 447}\n\nreal\t5m41.507s\nuser\t1m16.214s\nsys\t0m33.668s\n{\"dataset\": \"web\", \"digest\": \"ae40f4872de420b7e6c958183c5e5912b9beb5eb6b6232dead1bd5c388fd6a0a\", \"files\": 4604, \"camera_clips\": 1534}\n\nreal\t21m11.994s\nuser\t4m13.331s\nsys\t1m42.208s"
    },
    {
      "job_id": "20261212T193012Z_14c0387ef164_i4445-postmerge-hosted-ci",
      "name": "i4445-postmerge-hosted-ci",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 1330.532,
      "log": "[local path]",
      "log_excerpt": "{\"headSha\":\"0dff0cc42f6763d4cd9c31a016cfef4e9c7d8079\",\"headBranch\":\"codex/parent-4437-issue-4445-postmerge-check\",\"status\":\"completed\",\"conclusion\":\"failure\",\"job_count\":16,\"url\":\"https://github.com/Motoki0705/tennis-lab/actions/runs/49016408513\",\"createdAt\":\"2026-12-12T19:29:25Z\"}\nRun CI (49016408505) has already completed with 'failure'\n{\"headSha\":\"00f77c889a55f9363db5b1227d7d173d9ae47872\",\"headBranch\":\"main\",\"status\":\"completed\",\"conclusion\":\"failure\",\"job_count\":16,\"url\":\"https://github.com/Motoki0705/tennis-lab/actions/runs/49016408505\",\"createdAt\":\"2026-12-12T19:29:25Z\"}\n{\"base_failures\": 214, \"base_issues\": [], \"baseline_failures_absent\": 0, \"candidate_failures\": 214, \"candidate_issues\": [], \"new_failures\": []}"
    }
  ]
}
