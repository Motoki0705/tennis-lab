## parent CLI が確認した待機結果

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認し、失敗や取消があれば原因を修正して再実行する。問題がなければ commit・push・CI待ち、または後続jobの登録へ進む。
親の判断が必要なら、理由と必要な判断を返す。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261129T001326Z_4e04e3ddf0ce_meiji-v5-readback",
      "name": "meiji-v5-readback",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 114.698,
      "log": "[local path]",
      "log_excerpt": "      \"start_frame\": 0,\n      \"end_frame\": 271,\n      \"global_player_id\": \"player_04\"\n    },\n    {\n      \"start_frame\": 271,\n      \"end_frame\": 430,\n      \"global_player_id\": \"player_02\"\n    }\n  ]\n}\nv5 readback wall=114.67 s peak_rss=2162372 KiB"
    }
  ]
}
