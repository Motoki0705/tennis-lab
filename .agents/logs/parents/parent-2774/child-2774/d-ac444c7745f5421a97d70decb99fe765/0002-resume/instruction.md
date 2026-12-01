## parent CLI が確認した待機結果

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認し、失敗や取消があれば原因を修正して再実行する。問題がなければ commit・push・CI待ち、または後続jobの登録へ進む。
親の判断が必要なら、理由と必要な判断を返す。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261128T234405Z_bc26281c6ed7_meiji-v5-generate-verify",
      "name": "meiji-v5-generate-verify",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 1719.548,
      "log": "[local path]",
      "log_excerpt": "      \"net_clips\": 5,\n      \"net_events\": 6\n    },\n    \"test\": {\n      \"clips\": 11,\n      \"events\": 95,\n      \"net_clips\": 4,\n      \"net_events\": 4\n    }\n  }\n}\nv5 verify wall=779.78 s peak_rss=2251716 KiB"
    }
  ]
}
