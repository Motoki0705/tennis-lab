## parent CLI が確認した待機結果

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認し、失敗や取消があれば原因を修正して再実行する。問題がなければ commit・push・CI待ち、または後続jobの登録へ進む。
親の判断が必要なら、理由と必要な判断を返す。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261201T175942Z_8640d8db64df_court-weather-sun-prepush-results",
      "name": "court-weather-sun-prepush-results",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 288.49,
      "log": "[local path]",
      "log_excerpt": "839 nodes (788 run, 51 group) in ./knowledge/nodes — 0 error(s), 0 warning(s)."
    }
  ]
}
