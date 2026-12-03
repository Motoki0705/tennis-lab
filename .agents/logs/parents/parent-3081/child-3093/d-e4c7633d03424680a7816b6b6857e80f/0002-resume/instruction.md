## parent CLI が確認した待機結果

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認し、失敗や取消があれば原因を修正して再実行する。問題がなければ commit・push・CI待ち、または後続jobの登録へ進む。
親の判断が必要なら、理由と必要な判断を返す。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261201T171402Z_bfa108888ff1_meiji-ia-3093-bootstrap-3446",
      "name": "meiji-ia-3093-bootstrap-3446",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 287.054,
      "log": "[local path]",
      "log_excerpt": "bootstrap_lsf_job=3446 state=DONE exit_code=-\n[bootstrap] t=0s\n[bootstrap] t=0s\n[bootstrap] t=3s\n[bootstrap] t=263s\n[bootstrap] t=302s\n[bootstrap] t=478s\n[bootstrap] t=487s"
    }
  ]
}
