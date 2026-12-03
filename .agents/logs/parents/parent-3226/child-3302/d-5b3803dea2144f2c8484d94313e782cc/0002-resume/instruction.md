## parent CLI が確認した待機結果

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認し、失敗や取消があれば原因を修正して再実行する。問題がなければ commit・push・CI待ち、または後続jobの登録へ進む。
親の判断が必要なら、理由と必要な判断を返す。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261203T000919Z_db1ce4b9e00b_i3302-jacobian-replay-v2",
      "name": "i3302-jacobian-replay-v2",
      "state": "failed",
      "exit_code": 1,
      "duration_seconds": 81.633,
      "log": "[local path]",
      "log_excerpt": "Traceback (most recent call last):\nTypeError: bind_saved_engine() got an unexpected keyword argument 'require_environment'"
    }
  ]
}
