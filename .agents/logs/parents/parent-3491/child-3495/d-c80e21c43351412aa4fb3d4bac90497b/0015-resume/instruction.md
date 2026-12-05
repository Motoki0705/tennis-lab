## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・CI待ち、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261205T031538Z_219b552d88bf_e014-train-rule-trace",
      "name": "e014-train-rule-trace",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 33.613,
      "log": "[local path]",
      "log_excerpt": "Train-only traces verified for 23 cases and 47 clips\n23bcc24ee512ca55e3eba726f44a70e2584215a43270a9c17eebfc8f82d71100  [local path]"
    },
    {
      "job_id": "20261205T031538Z_db5f5ff591e1_e014-no-timing-stress",
      "name": "e014-no-timing-stress",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 337.24,
      "log": "[local path]",
      "log_excerpt": "Train-only output verified\n25b0f31749c95c9fe33bc03f39390000dd9449840a0a6fb9d45505a0d0845f07  [local path]"
    }
  ]
}
