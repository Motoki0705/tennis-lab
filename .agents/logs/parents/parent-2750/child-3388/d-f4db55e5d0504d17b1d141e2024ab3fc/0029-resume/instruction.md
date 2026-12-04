## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・CI待ち、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261204T024313Z_c580e12c5378_eval-3388-watch-m4-thinking-65536",
      "name": "eval-3388-watch-m4-thinking-65536",
      "state": "failed",
      "exit_code": 1,
      "duration_seconds": 1357.751,
      "log": "[local path]",
      "log_excerpt": "experiment_head=47702d3ea4e618e195abc7dd2b4bbe1ffaf9b1f9 mode=thinking samples=64 max_tokens=65536 context=69632 seqs=8 batched_tokens=16384\nNVIDIA A100 80GB PCIe, 10 MiB, 0 %\n      2 PSUSP\nsubmitting model=M4 mode=thinking-pilot engine=vllm\nmonitor_exit=1"
    }
  ]
}
