## parent CLI が確認した待機結果

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認し、失敗や取消があれば原因を修正して再実行する。問題がなければ commit・push・CI待ち、または後続jobの登録へ進む。
親の判断が必要なら、理由と必要な判断を返す。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261202T005616Z_30f2527fcf44_corpus-3145-source-discovery",
      "name": "corpus-3145-source-discovery",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 3993.976,
      "log": "[local path]",
      "log_excerpt": "local_jobs: waiting for local resources (cpu_slots: 9 reserved + 4 requested > 10 limit, memory_mib: 26704 reserved + 9216 requested > 26741 limit)\nlocal_jobs: waiting for local resources (cpu_slots: 8 reserved + 4 requested > 10 limit, memory_mib: 23632 reserved + 9216 requested > 26741 limit)\nlocal_jobs: waiting for local resources (cpu_slots: 7 reserved + 4 requested > 10 limit, memory_mib: 20560 reserved + 9216 requested > 26741 limit)\nlocal_jobs: waiting for local resources (cpu_slots: 9 reserved + 4 requested > 10 limit, memory_mib: 25760 reserved + 9216 requested > 26741 limit)\nlocal_jobs: waiting for local resources (cpu_slots: 10 reserved + 4 requested > 10 limit, memory_mib: 26016 reserved + 9216 requested > 26741 limit)\nlocal_jobs: waiting for local resources (cpu_slots: 8 reserved + 4 requested > 10 limit, memory_mib: 20816 reserved + 9216 requested > 26741 limit)\nja-rules completed\nen-rules completed\nja-coaching completed\nen-coaching completed\nja-science completed\nen-science completed"
    }
  ]
}
