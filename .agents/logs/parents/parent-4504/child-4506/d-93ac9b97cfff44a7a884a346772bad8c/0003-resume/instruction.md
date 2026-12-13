## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・PR報告、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261212T152657Z_d890ee574561_p4506-main-pinned",
      "name": "p4506-main-pinned",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 1037.678,
      "log": "[local path]",
      "log_excerpt": "[local path]"clip_count\": 69, \"fact_policy_selection\": \"strict\", \"fact_policy_sha256\": null, \"mode\": \"annotated_sequence\", \"snapshot_count\": 3304, \"statistics_version\": \"analytics_statistics.v19\", \"status\": \"complete\"}\n\", \"generation\": \"a531fd409dae32e38d7ffcd0dfe3a22fb48f9bc1a4f9966d099e9b73cbb3c6a3\", \"held\": 2777, \"kind\": \"main\", \"manifest\": \"d2814e8bcf0b7918a311b9922df2e884783fad0b1f136127a6615d3ebe948e2d\", \"seconds\": 1027.84, \"snapshot_rows\": {\"a531fd409dae32e38d7ffcd0dfe3a22fb48f9bc1a4f9966d099e9b73cbb3c6a3\": 3304}, \"source\": \"0d505f150dfaa7bce7c125800b3779559332616e\", \"version\": \"analytics_statistics.v19\"}\nstatistics.json {'total': 3304, 'main': 3304, 'missing': 0, 'extra': 0, 'diffs': {'value': 0, 'status': 0, 'unknown_by_reason': 0, 'estimate_kind': 0, 'numerator': 0, 'denominator': 0, 'lower_bound': 0, 'upper_bound': 0, 'candidate_count': 0, 'unknown_count': 0, 'excluded_by_reason': 0, 'practical_estimate': 0}}\nsame_database_strict.json {'total': 3304, 'main': 3304, 'missing': 0, 'extra': 0, 'diffs': {'value': 0, 'status': 0, 'unknown_by_reason': 0, 'estimate_kind': 0, 'numerator': 0, 'denominator': 0, 'lower_bound': 0, 'upper_bound': 0, 'candidate_count': 0, 'unknown_count': 0, 'excluded_by_reason': 0, 'practical_estimate': 0}}"
    }
  ]
}
