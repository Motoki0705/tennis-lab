## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・CI待ち、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261203T133543Z_8c52fc9f1e05_eval-3388-smoke-m4-cap1024",
      "name": "eval-3388-smoke-m4-cap1024",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 3170.895,
      "log": "[local path]",
      "log_excerpt": "      2 PSUSP\nexperiment_head=59ed52700eb2df1494759a522c6aa11ba04462ec\nJob <3483> is submitted to queue <gpu>.\n<<Waiting for dispatch ...>>\n<<Starting on meiji-ia>>\n<<Job is finished>>\nddb44c3b5aace1ba2fe243515bfad9d8ce944998c15bbdcc12c5be66af83c80a  raw.jsonl\nf99b693ca3e3718764c174717eefbbc5588b75ea688540cd9e242558fe2184f0  metrics.json\n95ec17128dd02a2f7c3bfb623dd27cfb169808308ee9777b332564e2b2e70941  run.json\n{\"same_inputs\": 64, \"max_tokens\": 1024, \"finish\": {\"stop\": 64}, \"token_lengths\": {\"min\": 23, \"median\": 31.0, \"p95\": 295, \"max\": 545}}\nModel loading took 51.01 GiB memory\nAvailable KV cache memory: 26.77 GiB"
    }
  ]
}
