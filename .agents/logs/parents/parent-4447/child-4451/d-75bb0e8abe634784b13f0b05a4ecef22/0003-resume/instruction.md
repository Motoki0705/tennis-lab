## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・PR報告、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261212T105453Z_5e7cd3b682bb_grpo-4451-prepush-submit",
      "name": "grpo-4451-prepush-submit",
      "state": "failed",
      "exit_code": 1,
      "duration_seconds": 764.209,
      "log": "[local path]",
      "log_excerpt": "remote:      https://github.com/Motoki0705/tennis-lab/pull/new/codex/parent-4447-issue-4451-primary        \nremote: \nTo github.com:Motoki0705/tennis-lab.git\n * [new branch]          HEAD -> codex/parent-4447-issue-4451-primary\nbranch 'codex/parent-4447-issue-4451-primary' set up to track 'origin/codex/parent-4447-issue-4451-primary'.\nFrom https://github.com/Motoki0705/tennis-lab\n * [new branch]          codex/parent-4447-issue-4451-primary -> origin/codex/parent-4447-issue-4451-primary\nname, memory.total [MiB], memory.used [MiB], utilization.gpu [%]\nNVIDIA A100 80GB PCIe, 81920 MiB, 10 MiB, 0 %\n3187 PSUSP\n3273 PSUSP\nmeiji-ia: uv.lock or build inputs differ; bootstrap the run commit in a separate root"
    }
  ]
}
