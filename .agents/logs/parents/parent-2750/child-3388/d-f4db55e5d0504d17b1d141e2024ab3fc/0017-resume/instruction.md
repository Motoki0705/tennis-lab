## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・CI待ち、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261203T130313Z_c9b425b58835_eval-3388-smoke-standard-m4",
      "name": "eval-3388-smoke-standard-m4",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 1062.44,
      "log": "[local path]",
      "log_excerpt": "local_jobs: waiting for local resources (cpu_slots: 10 reserved + 4 requested > 10 limit, memory_mib: 19456 reserved + 9216 requested > 26741 limit)\nNVIDIA A100 80GB PCIe, 10 MiB, 0 %\n      2 PSUSP\nexperiment_head=e4c5456bc2825d557257f10fb37767678a837ea4\nJob <3482> is submitted to queue <gpu>.\n<<Waiting for dispatch ...>>\n<<Starting on meiji-ia>>\n<<Job is finished>>"
    }
  ]
}
