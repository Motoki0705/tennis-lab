## parent CLI が確認した待機結果

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認し、失敗や取消があれば原因を修正して再実行する。問題がなければ commit・push・CI待ち、または後続jobの登録へ進む。
親の判断が必要なら、理由と必要な判断を返す。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261202T221418Z_9bc930b09ac1_domain-corpus-r2-revise",
      "name": "domain-corpus-r2-revise",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 2035.772,
      "log": "[local path]",
      "log_excerpt": "rules: author saved\ntechnique: author saved\nequipment: author saved\nbiomechanics: author saved\nboundaries: author saved\ntactics: author saved\nphysics: author saved\ntechnique-school: author saved\ntechnique-start: author saved\n{\"invocations\": 9, \"input_tokens\": 4338724, \"cached_input_tokens\": 3760640, \"uncached_input_tokens\": 578084, \"output_tokens\": 257307}"
    }
  ]
}
