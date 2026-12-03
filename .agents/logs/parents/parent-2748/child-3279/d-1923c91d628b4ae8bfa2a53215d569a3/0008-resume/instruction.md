## parent CLI が確認した待機結果

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認し、失敗や取消があれば原因を修正して再実行する。問題がなければ commit・push・CI待ち、または後続jobの登録へ進む。
親の判断が必要なら、理由と必要な判断を返す。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261203T023229Z_800b83c3252f_issue-3279-final-auto",
      "name": "issue-3279-final-auto",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 103.738,
      "log": "[local path]",
      "log_excerpt": "collected 4 items\n\ntests/integration/tennis_scene/analytics/test_auto_postgres.py ..        [ 50%]\ntests/integration/tennis_scene/analytics/test_identity_postgres.py ..    [100%]\n\n======================== 4 passed, 2 warnings in 19.70s ========================\n Container c15-i3279-verify-544721-postgres-1 Stopping \n Container c15-i3279-verify-544721-postgres-1 Stopped \n Container c15-i3279-verify-544721-postgres-1 Removing \n Container c15-i3279-verify-544721-postgres-1 Removed \n Network c15-i3279-verify-544721_default Removing \n Network c15-i3279-verify-544721_default Removed "
    },
    {
      "job_id": "20261203T023229Z_4dacd91ea0d6_issue-3279-final-prepush",
      "name": "issue-3279-final-prepush",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 388.742,
      "log": "[local path]",
      "log_excerpt": "851 nodes (800 run, 51 group) in ./knowledge/nodes — 0 error(s), 0 warning(s)."
    }
  ]
}
