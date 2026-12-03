## parent CLI が確認した待機結果

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認し、失敗や取消があれば原因を修正して再実行する。問題がなければ commit・push・CI待ち、または後続jobの登録へ進む。
親の判断が必要なら、理由と必要な判断を返す。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261202T131740Z_3d7eba6fb93a_e2e-3095-meiji-fixed-recover",
      "name": "e2e-3095-meiji-fixed-recover",
      "state": "failed",
      "exit_code": 1,
      "duration_seconds": 369.83,
      "log": "[local path]",
      "log_excerpt": "  \"state\": \"failed\",\n  \"reason\": \"command_failed\",\n      \"state\": \"failed\","
    }
  ]
}
