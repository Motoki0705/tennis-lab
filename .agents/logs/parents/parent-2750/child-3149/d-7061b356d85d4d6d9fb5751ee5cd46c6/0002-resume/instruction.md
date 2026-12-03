## parent CLI が確認した待機結果

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認し、失敗や取消があれば原因を修正して再実行する。問題がなければ commit・push・CI待ち、または後続jobの登録へ進む。
親の判断が必要なら、理由と必要な判断を返す。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261202T110208Z_90d69a8233e6_domain-corpus-inventory",
      "name": "domain-corpus-inventory",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 2258.271,
      "log": "[local path]",
      "log_excerpt": "biomechanics: inventory saved\nboundaries: inventory saved\nequipment: inventory saved\nphysics: inventory saved\nrules: inventory saved\ntactics: inventory saved\ntechnique: inventory saved\ntechnique-school: inventory saved\ntechnique-start: inventory saved\n{\"facts\": {\"conditions\": 503, \"exceptions\": 273}, \"known_facts_accounted_for\": 300, \"retention_ledger_sha256\": \"c692433da7ffaa533016365b0076a1ee3fc13997f36a541d08d06b59fc016164\", \"train_locators\": 109, \"unverified_source_locator_count\": 82}"
    }
  ]
}
