## parent CLI が確認した待機結果

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認し、失敗や取消があれば原因を修正して再実行する。問題がなければ commit・push・CI待ち、または後続jobの登録へ進む。
親の判断が必要なら、理由と必要な判断を返す。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261202T143853Z_2fb87341f794_i3228-host-replay",
      "name": "i3228-host-replay",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 1449.359,
      "log": "[local path]",
      "log_excerpt": "py-spy> Wrote raw flamegraph data to '[local path]'. Samples: 8426 Errors: 0"
    }
  ]
}
