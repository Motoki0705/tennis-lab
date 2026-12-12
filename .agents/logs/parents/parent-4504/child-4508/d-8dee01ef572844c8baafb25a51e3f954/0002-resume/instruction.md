## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・PR報告、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261212T174050Z_d8c98567497a_i4508-best",
      "name": "i4508-best",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 3003.91,
      "log": "[local path]",
      "log_excerpt": "local_jobs: waiting for local resources (memory_mib: 22528 reserved + 6144 requested > 26741 limit)\nlocal_jobs: waiting for local resources (cpu_slots: 9 reserved + 2 requested > 10 limit, memory_mib: 25600 reserved + 6144 requested > 26741 limit)\nlocal_jobs: waiting for local resources (cpu_slots: 9 reserved + 2 requested > 10 limit, memory_mib: 26624 reserved + 6144 requested > 26741 limit)\nlocal_jobs: waiting for local resources (memory_mib: 22528 reserved + 6144 requested > 26741 limit)\nlocal_jobs: waiting for local resources (cpu_slots: 10 reserved + 2 requested > 10 limit, memory_mib: 25600 reserved + 6144 requested > 26741 limit)\nlocal_jobs: waiting for local resources (memory_mib: 22528 reserved + 6144 requested > 26741 limit)\nlocal_jobs: waiting for local resources (cpu_slots: 9 reserved + 2 requested > 10 limit, memory_mib: 25600 reserved + 6144 requested > 26741 limit)\nlocal_jobs: waiting for local resources (cpu_slots: 9 reserved + 2 requested > 10 limit, memory_mib: 26624 reserved + 6144 requested > 26741 limit)\nlocal_jobs: waiting for local resources (memory_mib: 22528 reserved + 6144 requested > 26741 limit)\n{\"kind\": \"best\", \"head\": \"7c9626637ad49cc00ba9fbf5b8a40119945b1287\", \"seconds\": 1133.39, \"cells\": 3304, \"held\": 1965, \"traced\": 2580, \"database\": \"removed\", \"generation\": \"485a6c5f4af069285cd8f17b17a688d998ae3dec9bd5cb43d465cce2d3a68f53\", \"status\": {\"complete\": 562, \"partial\": 692, \"unavailable\": 2050}}\nield\": {\"bin_version\": 0, \"candidate_count\": 0, \"confirmation_evidence\": 0, \"definition_version\": 0, \"denominator\": 0, \"estimate_kind\": 0, \"excluded_by_reason\": 0, \"lower_bound\": 0, \"metric_id\": 0, \"numerator\": 0, \"practical_estimate\": 0, \"resolved_count\": 0, \"source_ids\": 0, \"status\": 0, \"subject_id\": 0, \"subject_type\": 0, \"unknown_by_reason\": 0, \"unknown_count\": 0, \"upper_bound\": 0, \"value\": 0}}\ntarget_holds {} untraced []"
    },
    {
      "job_id": "20261212T174050Z_78551da4b4be_i4508-strict",
      "name": "i4508-strict",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 1553.159,
      "log": "[local path]",
      "log_excerpt": "local_jobs: waiting for local resources (cpu_slots: 9 reserved + 2 requested > 10 limit, memory_mib: 23296 reserved + 6144 requested > 26741 limit)\nlocal_jobs: waiting for local resources (cpu_slots: 10 reserved + 2 requested > 10 limit, memory_mib: 26368 reserved + 6144 requested > 26741 limit)\nlocal_jobs: waiting for local resources (cpu_slots: 9 reserved + 2 requested > 10 limit, memory_mib: 25344 reserved + 6144 requested > 26741 limit)\nlocal_jobs: waiting for local resources (cpu_slots: 10 reserved + 2 requested > 10 limit, memory_mib: 25344 reserved + 6144 requested > 26741 limit)\nlocal_jobs: waiting for local resources (cpu_slots: 9 reserved + 2 requested > 10 limit, memory_mib: 21248 reserved + 6144 requested > 26741 limit)\nlocal_jobs: waiting for local resources (cpu_slots: 10 reserved + 2 requested > 10 limit, memory_mib: 25344 reserved + 6144 requested > 26741 limit)\nlocal_jobs: waiting for local resources (cpu_slots: 9 reserved + 2 requested > 10 limit, memory_mib: 24576 reserved + 6144 requested > 26741 limit)\n{\"kind\": \"strict\", \"head\": \"7c9626637ad49cc00ba9fbf5b8a40119945b1287\", \"seconds\": 1095.76, \"cells\": 3304, \"held\": 2777, \"traced\": 0, \"database\": \"removed\", \"generation\": \"64046997099e8ef1dfdbc9f5b4929bea2bcbdf2a3c2056405ffa603c23c3917e\", \"status\": {\"complete\": 160, \"partial\": 679, \"unavailable\": 2465}}"
    },
    {
      "job_id": "20261212T174051Z_4be5b2ce4bd9_i4508-main",
      "name": "i4508-main",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 2211.303,
      "log": "[local path]",
      "log_excerpt": "local_jobs: waiting for local resources (cpu_slots: 10 reserved + 2 requested > 10 limit, memory_mib: 25344 reserved + 6144 requested > 26741 limit)\nlocal_jobs: waiting for local resources (cpu_slots: 9 reserved + 2 requested > 10 limit, memory_mib: 24576 reserved + 6144 requested > 26741 limit)\nlocal_jobs: waiting for local resources (cpu_slots: 9 reserved + 2 requested > 10 limit, memory_mib: 26624 reserved + 6144 requested > 26741 limit)\nlocal_jobs: waiting for local resources (memory_mib: 23552 reserved + 6144 requested > 26741 limit)\nlocal_jobs: waiting for local resources (cpu_slots: 9 reserved + 2 requested > 10 limit, memory_mib: 26624 reserved + 6144 requested > 26741 limit)\nlocal_jobs: waiting for local resources (memory_mib: 22528 reserved + 6144 requested > 26741 limit)\nlocal_jobs: waiting for local resources (cpu_slots: 9 reserved + 2 requested > 10 limit, memory_mib: 25600 reserved + 6144 requested > 26741 limit)\nlocal_jobs: waiting for local resources (cpu_slots: 9 reserved + 2 requested > 10 limit, memory_mib: 26624 reserved + 6144 requested > 26741 limit)\nlocal_jobs: waiting for local resources (memory_mib: 23552 reserved + 6144 requested > 26741 limit)\nlocal_jobs: waiting for local resources (cpu_slots: 9 reserved + 2 requested > 10 limit, memory_mib: 26624 reserved + 6144 requested > 26741 limit)\nlocal_jobs: waiting for local resources (memory_mib: 22528 reserved + 6144 requested > 26741 limit)\n{\"kind\": \"main\", \"head\": \"66c6ed85e99cef0e74d94cb4ebd7d439e628262d\", \"seconds\": 1181.29, \"cells\": 3304, \"held\": 2777, \"traced\": 0, \"database\": \"removed\", \"generation\": \"2c11bd20f843bf2d25033f8c310f0347ba0aa6906a95b3a8ac2f79217f2f617c\", \"status\": {\"complete\": 160, \"partial\": 679, \"unavailable\": 2465}}"
    },
    {
      "job_id": "20261212T174051Z_6e5506d94c3c_i4508-prepush",
      "name": "i4508-prepush",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 678.507,
      "log": "[local path]",
      "log_excerpt": "local_jobs: waiting for local resources (memory_mib: 23296 reserved + 4096 requested > 26741 limit)\nlocal_jobs: waiting for local resources (cpu_slots: 10 reserved + 1 requested > 10 limit, memory_mib: 26368 reserved + 4096 requested > 26741 limit)\nlocal_jobs: waiting for local resources (memory_mib: 25344 reserved + 4096 requested > 26741 limit)\nlocal_jobs: waiting for local resources (cpu_slots: 10 reserved + 1 requested > 10 limit, memory_mib: 25344 reserved + 4096 requested > 26741 limit)\n\n======================= 275 passed in 293.00s (0:04:52) ========================\nPre-push pytest exited 0 in 300.60s"
    },
    {
      "job_id": "20261212T174051Z_21166e08dded_i4508-regression",
      "name": "i4508-regression",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 455.002,
      "log": "[local path]",
      "log_excerpt": "local_jobs: waiting for local resources (cpu_slots: 9 reserved + 2 requested > 10 limit, memory_mib: 23296 reserved + 4096 requested > 26741 limit)\nlocal_jobs: waiting for local resources (cpu_slots: 10 reserved + 2 requested > 10 limit, memory_mib: 26368 reserved + 4096 requested > 26741 limit)\nlocal_jobs: waiting for local resources (cpu_slots: 9 reserved + 2 requested > 10 limit, memory_mib: 25344 reserved + 4096 requested > 26741 limit)\n============================= 924 passed in 57.14s =============================\n================== 32 passed, 3 warnings in 124.49s (0:02:04) =================="
    }
  ]
}
