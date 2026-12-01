## parent CLI が確認した待機結果

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認し、失敗や取消があれば原因を修正して再実行する。問題がなければ commit・push・CI待ち、または後続jobの登録へ進む。
親の判断が必要なら、理由と必要な判断を返す。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261130T033935Z_b5a2746df091_registry-status-abba",
      "name": "registry-status-abba",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 345.207,
      "log": "[local path]",
      "log_excerpt": "{\"output\": \"./.native/paired-profile.Tr97ZD/status-abba/baseline-1\", \"processes\": 30, \"errors\": 0, \"state\": {\"records\": 68, \"total_bytes\": 28192363, \"max_bytes\": 9944642}}\n{\"output\": \"./.native/paired-profile.Tr97ZD/status-abba/candidate-1\", \"processes\": 30, \"errors\": 0, \"state\": {\"records\": 68, \"total_bytes\": 28192373, \"max_bytes\": 9944642}}\n{\"output\": \"./.native/paired-profile.Tr97ZD/status-abba/candidate-2\", \"processes\": 30, \"errors\": 0, \"state\": {\"records\": 68, \"total_bytes\": 28192373, \"max_bytes\": 9944642}}\n{\"output\": \"./.native/paired-profile.Tr97ZD/status-abba/baseline-2\", \"processes\": 30, \"errors\": 0, \"state\": {\"records\": 68, \"total_bytes\": 28192363, \"max_bytes\": 9944642}}"
    }
  ]
}
