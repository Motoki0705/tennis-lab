## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・PR報告、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261209T142721Z_7416b2ff66c6_i4067-vllm-cpu-render-parity-entrypoint",
      "name": "i4067-vllm-cpu-render-parity-entrypoint",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 122.578,
      "log": "[local path]",
      "log_excerpt": "{\"profile\": \"m2-base\", \"condition\": \"evaluation-greedy\", \"sample_id\": \"video_000/clip_033/upstream_pred/218-bounce\", \"evaluation_count\": 4115, \"gateway_count\": 4115, \"mismatches\": []}\n{\"profile\": \"m2-grpo-runA-e01\", \"condition\": \"rl-run-a-training-sampling\", \"sample_id\": \"video_000/clip_033/upstream_pred/218-bounce\", \"evaluation_count\": 4113, \"gateway_count\": 4113, \"mismatches\": []}\n{\"profile\": \"m2-base\", \"condition\": \"evaluation-greedy\", \"sample_id\": \"GRW4OUknRwg__f46ee0cfb3db53fd__f000056800-000057450/web_annotation/e010\", \"evaluation_count\": 2513, \"gateway_count\": 2513, \"mismatches\": []}\n{\"profile\": \"m2-grpo-runA-e01\", \"condition\": \"rl-run-a-training-sampling\", \"sample_id\": \"GRW4OUknRwg__f46ee0cfb3db53fd__f000056800-000057450/web_annotation/e010\", \"evaluation_count\": 2511, \"gateway_count\": 2511, \"mismatches\": []}\n{\"profile\": \"m2-base\", \"condition\": \"evaluation-greedy\", \"sample_id\": \"1WAjW7l89YQ__56e36db935f82937__f000007582-000008361/web_annotation/e008\", \"evaluation_count\": 2513, \"gateway_count\": 2513, \"mismatches\": []}\n{\"profile\": \"m2-grpo-runA-e01\", \"condition\": \"rl-run-a-training-sampling\", \"sample_id\": \"1WAjW7l89YQ__56e36db935f82937__f000007582-000008361/web_annotation/e008\", \"evaluation_count\": 2511, \"gateway_count\": 2511, \"mismatches\": []}\n{\"profile\": \"m2-base\", \"condition\": \"evaluation-greedy\", \"sample_id\": \"-ygefQ6dXFc__8609b19949134194__f000000695-000001345[local path]", \"evaluation_count\": 1829, \"gateway_count\": 1829, \"mismatches\": []}\n{\"profile\": \"m2-grpo-runA-e01\", \"condition\": \"rl-run-a-training-sampling\", \"sample_id\": \"-ygefQ6dXFc__8609b19949134194__f000000695-000001345[local path]", \"evaluation_count\": 1827, \"gateway_count\": 1827, \"mismatches\": []}\n{\"profile\": \"m2-base\", \"condition\": \"db-qa-evaluation-greedy\", \"sample_id\": \"bounce_within_fixed_window:50ffdc642f6516a3@5472770f\", \"evaluation_count\": 2137, \"gateway_count\": 2137, \"mismatches\": []}\n{\"profile\": \"m2-grpo-runA-e01\", \"condition\": \"rl-run-a-training-sampling\", \"sample_id\": \"bounce_within_fixed_window:50ffdc642f6516a3@5472770f\", \"evaluation_count\": 2135, \"gateway_count\": 2135, \"mismatches\": []}\n{\"profile\": \"m2-base\", \"condition\": \"db-qa-evaluation-greedy\", \"sample_id\": \"net_split_time_comparison:fc675484942355b6@15c5da6f\", \"evaluation_count\": 3916, \"gateway_count\": 3916, \"mismatches\": []}\n{\"profile\": \"m2-grpo-runA-e01\", \"condition\": \"rl-run-a-training-sampling\", \"sample_id\": \"net_split_time_comparison:fc675484942355b6@15c5da6f\", \"evaluation_count\": 3914, \"gateway_count\": 3914, \"mismatches\": []}"
    },
    {
      "job_id": "20261209T142721Z_4a60bb4f8945_i4067-prepush-publish-v5",
      "name": "i4067-prepush-publish-v5",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 264.527,
      "log": "[local path]",
      "log_excerpt": ".....                                                                    [100%]\n\n======================= 278 passed in 251.60s (0:04:11) ========================\nPre-push pytest exited 0 in 256.63s\nremote: \nremote: Create a pull request for 'codex/parent-3911-issue-4067-primary' on GitHub by visiting:        \nremote:      https://github.com/Motoki0705/tennis-lab/pull/new/codex/parent-3911-issue-4067-primary        \nremote: \nTo github.com:Motoki0705/tennis-lab.git\n * [new branch]          codex/parent-3911-issue-4067-primary -> codex/parent-3911-issue-4067-primary\nbranch 'codex/parent-3911-issue-4067-primary' set up to track 'origin/codex/parent-3911-issue-4067-primary'.\nhttps://github.com/Motoki0705/tennis-lab/pull/4081"
    }
  ]
}
