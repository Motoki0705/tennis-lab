## parent CLI が確認した待機結果

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認し、失敗や取消があれば原因を修正して再実行する。問題がなければ commit・push・CI待ち、または後続jobの登録へ進む。
親の判断が必要なら、理由と必要な判断を返す。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261202T114117Z_efb806d4e66e_domain-corpus-curation-pilot",
      "name": "domain-corpus-curation-pilot",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 4147.523,
      "log": "[local path]",
      "log_excerpt": "local_jobs: waiting for local resources (cpu_slots: 10 reserved + 1 requested > 10 limit, memory_mib: 25088 reserved + 2048 requested > 26741 limit)\nlocal_jobs: waiting for local resources (cpu_slots: 10 reserved + 1 requested > 10 limit, memory_mib: 25600 reserved + 2048 requested > 26741 limit)\nlocal_jobs: waiting for local resources (cpu_slots: 10 reserved + 1 requested > 10 limit, memory_mib: 26624 reserved + 2048 requested > 26741 limit)\nrules: author saved\ntechnique: author saved\nequipment: author saved\nrules: review saved\ntechnique: review saved\nequipment: review saved\n{\"invocations\": 15, \"input_tokens\": 12561728, \"cached_input_tokens\": 11268608, \"uncached_input_tokens\": 1293120, \"output_tokens\": 461065}\npilot: 22 verified IDs, 59/92 approved sentences, 3129 M2 synthetic body tokens"
    }
  ]
}
