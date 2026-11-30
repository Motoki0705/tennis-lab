## parent CLI が確認した待機結果

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認し、失敗や取消があれば原因を修正して再実行する。問題がなければ commit・push・CI待ち、または後続jobの登録へ進む。
親の判断が必要なら、理由と必要な判断を返す。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261130T080258Z_0a464f5f8613_registry-c5-register-profile",
      "name": "registry-c5-register-profile",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 166.113,
      "log": "[local path]",
      "log_excerpt": "{\"output\": \"./.native/c5-register-profile.xgE966/results/candidate\", \"processes\": 35, \"errors\": 0, \"state\": {\"records\": 68, \"total_bytes\": 28192363, \"max_bytes\": 9944642}}"
    }
  ]
}
