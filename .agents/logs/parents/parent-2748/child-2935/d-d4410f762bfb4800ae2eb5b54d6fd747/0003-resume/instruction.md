## parent CLI が確認した待機結果

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認し、失敗や取消があれば原因を修正して再実行する。問題がなければ commit・push・CI待ち、または後続jobの登録へ進む。
親の判断が必要なら、理由と必要な判断を返す。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261130T003136Z_4e6c7360b134_c2-pr-v5-final",
      "name": "c2-pr-v5-final",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 663.246,
      "log": "[local path]",
      "log_excerpt": "    \"first_server\": \"A\",\n    \"frame\": 131,\n    \"match_settings_sha256\": \"278a0d9b7af3de4c5ea09272decfa12239a34cd4d4419390e2e3e951a1e56f79\",\n    \"team_a_court_side\": 1\n  },\n  \"team_mapping_comparison\": {\n    \"agreement\": 84680,\n    \"clips\": 69,\n    \"compared\": 84680,\n    \"unit\": \"clip_frame_court_side_with_both_labels\"\n  }\n}"
    }
  ]
}
