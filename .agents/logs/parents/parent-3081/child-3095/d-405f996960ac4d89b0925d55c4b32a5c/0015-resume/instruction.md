## parent CLI が確認した待機結果

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認し、失敗や取消があれば原因を修正して再実行する。問題がなければ commit・push・CI待ち、または後続jobの登録へ進む。
親の判断が必要なら、理由と必要な判断を返す。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261202T154102Z_e13de51fb16f_e2e-3095-meiji-shared-recover",
      "name": "e2e-3095-meiji-shared-recover",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 1326.403,
      "log": "[local path]",
      "log_excerpt": "      \"at\": \"2026-12-02T15:48:31Z\"\n    },\n    {\n      \"state\": \"finalizing\",\n      \"at\": \"2026-12-02T16:01:21Z\"\n    },\n    {\n      \"state\": \"completed\",\n      \"at\": \"2026-12-02T16:01:21Z\"\n    }\n  ]\n}"
    }
  ]
}
