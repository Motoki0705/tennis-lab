## parent CLI が確認した待機結果

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認し、失敗や取消があれば原因を修正して再実行する。問題がなければ commit・push・CI待ち、または後続jobの登録へ進む。
親の判断が必要なら、理由と必要な判断を返す。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261202T052500Z_835fd8940247_tennis-corpus-curation-pilot",
      "name": "tennis-corpus-curation-pilot",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 1860.534,
      "log": "[local path]",
      "log_excerpt": "rules: author saved\ntechnique: author saved\nequipment: author saved\nrules: review saved\ntechnique: review saved\nequipment: review saved\n{\"invocations\": 6, \"input_tokens\": 1990145, \"cached_input_tokens\": 1587328, \"uncached_input_tokens\": 402817, \"output_tokens\": 169084}\npilot: 22 verified IDs, 45/101 approved sentences, 1635 M2 synthetic body tokens"
    }
  ]
}
