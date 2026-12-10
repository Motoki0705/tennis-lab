## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・PR報告、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261209T135028Z_1decc93e8964_i4066-openwebui-pypi",
      "name": "i4066-openwebui-pypi",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 386.417,
      "log": "[local path]",
      "log_excerpt": null
    },
    {
      "job_id": "20261209T135029Z_03cb838fc5ed_i4066-librechat-source",
      "name": "i4066-librechat-source",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 516.049,
      "log": "[local path]",
      "log_excerpt": "local_jobs: waiting for local resources (cpu_slots: 9 reserved + 3 requested > 10 limit)"
    },
    {
      "job_id": "20261209T135254Z_f46803ebf11e_i4066-mongodb-tarball",
      "name": "i4066-mongodb-tarball",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 263.463,
      "log": "[local path]",
      "log_excerpt": "local_jobs: waiting for local resources (cpu_slots: 10 reserved + 1 requested > 10 limit)"
    },
    {
      "job_id": "20261209T135359Z_014428106ec6_i4066-reference-tokens",
      "name": "i4066-reference-tokens",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 274.342,
      "log": "[local path]",
      "log_excerpt": "local_jobs: waiting for local resources (cpu_slots: 10 reserved + 2 requested > 10 limit)\nlocal_jobs: waiting for local resources (cpu_slots: 9 reserved + 2 requested > 10 limit)\nlocal_jobs: waiting for local resources (cpu_slots: 10 reserved + 2 requested > 10 limit)\nlocal_jobs: waiting for local resources (cpu_slots: 9 reserved + 2 requested > 10 limit)"
    }
  ]
}
