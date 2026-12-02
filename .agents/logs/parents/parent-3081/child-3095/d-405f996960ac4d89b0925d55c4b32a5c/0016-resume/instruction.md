## parent CLI が確認した待機結果

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認し、失敗や取消があれば原因を修正して再実行する。問題がなければ commit・push・CI待ち、または後続jobの登録へ進む。
親の判断が必要なら、理由と必要な判断を返す。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261202T161435Z_a115126db368_e2e-3095-meiji-cleanup-preserve-bootstrap",
      "name": "e2e-3095-meiji-cleanup-preserve-bootstrap",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 202.324,
      "log": "[local path]",
      "log_excerpt": "Verified 6 archived run statuses and an empty task data directory\n{\"run_id\": \"20261202T154210Z-1c74\", \"source_removed\": true}\n{\"runs_removed\": 6, \"data_removed\": true, \"job_scratch_present\": 0, \"bootstrap_available\": true, \"bootstrap_logs_preserved\": true}"
    }
  ]
}
