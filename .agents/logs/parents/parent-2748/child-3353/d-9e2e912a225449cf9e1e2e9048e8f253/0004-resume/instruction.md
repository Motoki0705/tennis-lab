## parent CLI が確認した待機結果

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認し、失敗や取消があれば原因を修正して再実行する。問題がなければ commit・push・CI待ち、または後続jobの登録へ進む。
親の判断が必要なら、理由と必要な判断を返す。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261203T044241Z_448522d10586_c18-frozen-evaluation",
      "name": "c18-frozen-evaluation",
      "state": "failed",
      "exit_code": 2,
      "duration_seconds": 6.426,
      "log": "[local path]",
      "log_excerpt": "compare.py: error: unrecognized arguments: + +"
    }
  ]
}
