## parent CLI が確認した待機結果

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認し、失敗や取消があれば原因を修正して再実行する。問題がなければ commit・push・CI待ち、または後続jobの登録へ進む。
親の判断が必要なら、理由と必要な判断を返す。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261203T045630Z_381c73504bd3_c18-prepush",
      "name": "c18-prepush",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 287.545,
      "log": "[local path]",
      "log_excerpt": "854 nodes (803 run, 51 group) in ./knowledge/nodes — 0 error(s), 0 warning(s)."
    }
  ]
}
