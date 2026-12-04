## parent CLI が確認した待機結果

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認し、失敗や取消があれば原因を修正して再実行する。問題がなければ commit・push・CI待ち、または後続jobの登録へ進む。
親の判断が必要なら、理由と必要な判断を返す。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261202T232708Z_a509041569aa_domain-corpus-r2-review-resume",
      "name": "domain-corpus-r2-review-resume",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 3669.733,
      "log": "[local path]",
      "log_excerpt": "rules: review saved\ntechnique: review saved\nequipment: review saved\nbiomechanics: review saved\nboundaries: review saved\ntactics: review saved\nphysics: review saved\ntechnique-school: review saved\ntechnique-start: review saved\n{\"invocations\": 18, \"input_tokens\": 13009604, \"cached_input_tokens\": 11519360, \"uncached_input_tokens\": 1490244, \"output_tokens\": 580164}"
    }
  ]
}
