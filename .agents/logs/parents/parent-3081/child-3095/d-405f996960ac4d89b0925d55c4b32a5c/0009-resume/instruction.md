## parent CLI が確認した待機結果

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認し、失敗や取消があれば原因を修正して再実行する。問題がなければ commit・push・CI待ち、または後続jobの登録へ進む。
親の判断が必要なら、理由と必要な判断を返す。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261202T134525Z_3c5648d9938c_e2e-3095-meiji-ball-recover",
      "name": "e2e-3095-meiji-ball-recover",
      "state": "failed",
      "exit_code": 3,
      "duration_seconds": 101.527,
      "log": "[local path]",
      "log_excerpt": "2026/12/02 22:47:06 Failed to cat: directory not found"
    }
  ]
}
