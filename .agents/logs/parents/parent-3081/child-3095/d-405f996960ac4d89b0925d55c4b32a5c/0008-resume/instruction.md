## parent CLI が確認した待機結果

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認し、失敗や取消があれば原因を修正して再実行する。問題がなければ commit・push・CI待ち、または後続jobの登録へ進む。
親の判断が必要なら、理由と必要な判断を返す。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261202T133340Z_e34b326d5204_e2e-3095-meiji-layout-recover",
      "name": "e2e-3095-meiji-layout-recover",
      "state": "failed",
      "exit_code": 1,
      "duration_seconds": 107.861,
      "log": "[local path]",
      "log_excerpt": "  ],\n  \"outputs\": {\n    \"drive_path\": \"outputs/tennis_scene/generate/meiji-ia-e2e-clip-037/20261202T133218Z-b4be\",\n    \"last_saved_at\": null\n  },\n  \"history\": [\n    {\n      \"state\": \"submitted\",\n      \"at\": \"2026-12-02T13:32:18Z\"\n    }\n  ]\n}"
    }
  ]
}
