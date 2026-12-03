## parent CLI が確認した待機結果

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認し、失敗や取消があれば原因を修正して再実行する。問題がなければ commit・push・CI待ち、または後続jobの登録へ進む。
親の判断が必要なら、理由と必要な判断を返す。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261202T001800Z_b7d02573331f_i3136-web-events-startup",
      "name": "i3136-web-events-startup",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 630.399,
      "log": "[local path]",
      "log_excerpt": "\"first wave started; at least three primary annotations passed validation\", \"primary_started_first_wave\": 30, \"primary_completed_first_wave\": 3, \"primary_terminal_failures_first_wave\": {}, \"primary_retries_first_wave\": {}, \"mean_primary_wall_seconds\": 360.55129313468933, \"mean_input_tokens\": 467889.6666666667, \"mean_cached_input_tokens\": 357162.6666666667, \"mean_output_tokens\": 15642.666666666666}"
    }
  ]
}
