## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・PR報告、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261212T190027Z_778ec56149fb_i4508-trace-localdb",
      "name": "i4508-trace-localdb",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 552.057,
      "log": "[local path]",
      "log_excerpt": "local_jobs: waiting for local resources (cpu_slots: 9 reserved + 2 requested > 10 limit, memory_mib: 26624 reserved + 6144 requested > 26741 limit)\nlocal_jobs: waiting for local resources (memory_mib: 22528 reserved + 6144 requested > 26741 limit)\nlocal_jobs: waiting for local resources (cpu_slots: 9 reserved + 2 requested > 10 limit, memory_mib: 23040 reserved + 6144 requested > 26741 limit)\n{\"kind\": \"best\", \"head\": \"c9229c943a8f5408bda29c7fef433ccc32f9c519\", \"seconds\": 200.32, \"cells\": 3304, \"held\": 1965, \"traced\": 2580, \"database\": \"removed\", \"generation\": \"8c67d7c6c818648787bcdd90a8b0b563c9ad8b90b7f76498b98ba7c9d843383d\", \"status\": {\"complete\": 562, \"partial\": 692, \"unavailable\": 2050}}\n{\"kind\": \"strict\", \"head\": \"c9229c943a8f5408bda29c7fef433ccc32f9c519\", \"seconds\": 176.93, \"cells\": 3304, \"held\": 2777, \"traced\": 0, \"database\": \"removed\", \"generation\": \"8887382645000ae844b60cd21290e81b51f6cb640d1a6d3bfc9be9ecdadc02f6\", \"status\": {\"complete\": 160, \"partial\": 679, \"unavailable\": 2465}}\nield\": {\"bin_version\": 0, \"candidate_count\": 0, \"confirmation_evidence\": 0, \"definition_version\": 0, \"denominator\": 0, \"estimate_kind\": 0, \"excluded_by_reason\": 0, \"lower_bound\": 0, \"metric_id\": 0, \"numerator\": 0, \"practical_estimate\": 0, \"resolved_count\": 0, \"source_ids\": 0, \"status\": 0, \"subject_id\": 0, \"subject_type\": 0, \"unknown_by_reason\": 0, \"unknown_count\": 0, \"upper_bound\": 0, \"value\": 0}}\ntarget_holds {} untraced []\ntrace comparison {'cells': 3304, 'conflicts': 15, 'with_call_at_center': 15, 'other_changes': 0}"
    }
  ]
}
