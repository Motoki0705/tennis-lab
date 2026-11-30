## parent CLI が確認した待機結果

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認し、失敗や取消があれば原因を修正して再実行する。問題がなければ commit・push・CI待ち、または後続jobの登録へ進む。
親の判断が必要なら、理由と必要な判断を返す。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261130T031140Z_a855f81e734e_registry-paired-profile",
      "name": "registry-paired-profile",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 1330.359,
      "log": "[local path]",
      "log_excerpt": "{\"output\": \"./.native/paired-profile.Tr97ZD/baseline\", \"processes\": 168, \"errors\": 0, \"state\": {\"records\": 68, \"total_bytes\": 28192223, \"max_bytes\": 9944642}}\n{\"output\": \"./.native/paired-profile.Tr97ZD/candidate\", \"processes\": 168, \"errors\": 0, \"state\": {\"records\": 68, \"total_bytes\": 28192233, \"max_bytes\": 9944642}}\ntest result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 1 filtered out; finished in 0.72s"
    }
  ]
}
