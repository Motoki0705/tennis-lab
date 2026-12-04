## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・CI待ち、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261203T113441Z_2779850bcc8d_eval-3388-smoke-standard-m123",
      "name": "eval-3388-smoke-standard-m123",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 516.183,
      "log": "[local path]",
      "log_excerpt": "NVIDIA A100 80GB PCIe, 10 MiB, 0 %\n      2 PSUSP\nexperiment_head=e4c5456bc2825d557257f10fb37767678a837ea4\nJob <3478> is submitted to queue <gpu>.\n<<Waiting for dispatch ...>>\n<<Starting on meiji-ia>>\n<<Job is finished>>"
    }
  ]
}
