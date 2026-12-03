## parent CLI が確認した待機結果

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認し、失敗や取消があれば原因を修正して再実行する。問題がなければ commit・push・CI待ち、または後続jobの登録へ進む。
親の判断が必要なら、理由と必要な判断を返す。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261203T025516Z_f32b6677b785_check-3339",
      "name": "check-3339",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 20.027,
      "log": "[local path]",
      "log_excerpt": "737d586d61fa54eb4a4e3c957af0b140f972f09c"
    }
  ]
}
