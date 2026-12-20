## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・PR報告、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261220T010723Z_ccf22b447609_tl4816-reviewed-c16",
      "name": "tl4816-reviewed-c16",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 2394.209,
      "log": "[local path]",
      "log_excerpt": "consent.json status 0 seconds 4.9\nStarting strict/verify.json\nstrict/verify.json status 0 seconds 43.919\nstrict {'estimation_mode': 'strict', 'metric_cells': 3412, 'matching_cells': 3412, 'winners_matching_evaluation': 69, 'terminal_causes_matching_evaluation': 26, 'terminal_cause_estimates': {}, 'terminal_cause_holds': {'human_review_conflict': 1, 'terminal_gt_below_min_confidence': 10, 'terminal_gt_source_not_selected': 32}}\nStarting best/verify.json\nbest/verify.json status 0 seconds 44.1\nbest {'estimation_mode': 'best_estimate', 'metric_cells': 3412, 'matching_cells': 3412, 'winners_matching_evaluation': 69, 'terminal_causes_matching_evaluation': 26, 'terminal_cause_estimates': {'sequence_cause_agrees_with_review': 3, 'unreviewed_point_sequence_cause': 32}, 'terminal_cause_holds': {'human_review_conflict': 1, 'terminal_gt_below_min_confidence': 7}}\nStarting shot-evidence.json\nshot-evidence.json status 0 seconds 13.089\nStarting postgres.log\npostgres.log status 0 seconds 45.247\nRemaining {'container': False, 'volume': False}"
    }
  ]
}
