## parent CLI が確認した待機結果

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認し、失敗や取消があれば原因を修正して再実行する。問題がなければ commit・push・CI待ち、または後続jobの登録へ進む。
親の判断が必要なら、理由と必要な判断を返す。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261202T062059Z_de0e88175cc3_tennis-corpus-curation-v2-remaining",
      "name": "tennis-corpus-curation-v2-remaining",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 3117.336,
      "log": "[local path]",
      "log_excerpt": "biomechanics: author saved\nboundaries: author saved\ntactics: author saved\nphysics: author saved\nbiomechanics: review saved\nboundaries: review saved\ntactics: review saved\nphysics: review saved\n{\"invocations\": 14, \"input_tokens\": 5336266, \"cached_input_tokens\": 4400128, \"uncached_input_tokens\": 936138, \"output_tokens\": 360803}"
    }
  ]
}
