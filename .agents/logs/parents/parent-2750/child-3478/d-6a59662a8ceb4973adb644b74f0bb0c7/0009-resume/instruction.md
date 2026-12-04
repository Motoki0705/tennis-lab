## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・CI待ち、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261204T114923Z_9145caf92608_m5-3478-thinking-profile-free-64",
      "name": "m5-3478-thinking-profile-free-64",
      "state": "failed",
      "exit_code": 1,
      "duration_seconds": 1345.476,
      "log": "[local path]",
      "log_excerpt": "{\"state\":\"failed\",\"exit_code\":1,\"reason\":\"command_failed\",\"head\":\"7d5892f6dc30ad50e3e32a10fe5286a7e573c0e4\",\"lsf_job_id\":\"3542\",\"ended_at\":\"2026-12-04T12:11:44Z\",\"outputs\":{\"drive_path\":\"outputs/event_vlm/evaluate/a0-qwen4-64/20261204T114924Z-68cf\",\"last_saved_at\":null}}\nAttributeError: 'IterationStats' object has no attribute 'num_preempted_reqs'. Did you mean: 'num_corrupted_reqs'?\nTraceback (most recent call last):\n    raise RuntimeError(f\"M5 probe {spec.name} exited {completed.returncode}\")\nRuntimeError: M5 probe 1seq-8192tokens-mtp0 exited 1"
    }
  ]
}
