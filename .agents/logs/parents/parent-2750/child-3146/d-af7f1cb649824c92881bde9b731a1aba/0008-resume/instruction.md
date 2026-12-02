## parent CLI が確認した待機結果

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認し、失敗や取消があれば原因を修正して再実行する。問題がなければ commit・push・CI待ち、または後続jobの登録へ進む。
親の判断が必要なら、理由と必要な判断を返す。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261202T083425Z_f007dcf01a2a_tennis-corpus-curation-prepush-r1",
      "name": "tennis-corpus-curation-prepush-r1",
      "state": "failed",
      "exit_code": 1,
      "duration_seconds": 50.299,
      "log": "[local path]",
      "log_excerpt": "ERROR: knowledge/runs/run-i3136-web-event-partial/metrics.json: removed file is missing its deletion record\nERROR: knowledge/runs/run-i3136-web-event-partial/verify_partial.py: removed file is missing its deletion record\nERROR: knowledge/runs/run-i3136-web-event-pilot/inventory-summary.json: removed file is missing its deletion record\nERROR: knowledge/runs/run-i3136-web-event-pilot/metrics.json: removed file is missing its deletion record\nERROR: knowledge/runs/run-i3136-web-event-pilot/pilot-artifacts.json: removed file is missing its deletion record\nERROR: knowledge/runs/run-i3136-web-event-pilot/verify_pilot.py: removed file is missing its deletion record\nERROR: annotation: .sequence must retain at least base allocation 4, even after deleting nodes\n841 nodes (790 run, 51 group) in ./knowledge/nodes — 7 error(s), 0 warning(s)."
    }
  ]
}
