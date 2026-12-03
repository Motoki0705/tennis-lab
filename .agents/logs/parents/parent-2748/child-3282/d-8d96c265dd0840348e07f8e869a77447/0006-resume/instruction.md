## parent CLI が確認した待機結果

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認し、失敗や取消があれば原因を修正して再実行する。問題がなければ commit・push・CI待ち、または後続jobの登録へ進む。
親の判断が必要なら、理由と必要な判断を返す。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261203T013559Z_bb3390a2ae0d_meiji-v6-review-prepush",
      "name": "meiji-v6-review-prepush",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 320.074,
      "log": "[local path]",
      "log_excerpt": "849 nodes (798 run, 51 group) in ./knowledge/nodes — 0 error(s), 0 warning(s)."
    }
  ]
}
