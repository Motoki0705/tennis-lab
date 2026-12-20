## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・PR報告、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261220T015226Z_020750c823a3_tl4816-prepush-aligned",
      "name": "tl4816-prepush-aligned",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 86.077,
      "log": "[local path]",
      "log_excerpt": "skip runtime-verification (no matching change)\n============================= test session starts ==============================\nplatform linux -- Python 3.11.15, pytest-9.2.0, pluggy-1.6.0\nrootdir: [local path] pyproject.toml\nplugins: cov-7.1.0, hydra-core-1.3.6, anyio-4.13.0, xdist-3.8.0\ncollected 4 items\n\ntests/e2e/development/test_architecture_boundaries.py ....               [100%]\n\n========================= 4 passed in 81.61s (0:01:21) =========================\nPre-push pytest exited 0 in 85.84s"
    },
    {
      "job_id": "20261220T015227Z_f89e6eaca6cf_tl4816-reviewed-aligned",
      "name": "tl4816-reviewed-aligned",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 1656.191,
      "log": "[local path]",
      "log_excerpt": "consent.json status 0 seconds 3.922\nStarting strict/verify.json\nstrict/verify.json status 0 seconds 34.688\nstrict {'estimation_mode': 'strict', 'metric_cells': 3412, 'matching_cells': 3412, 'winners_matching_evaluation': 69, 'terminal_causes_matching_evaluation': 26, 'terminal_cause_estimates': {}, 'terminal_cause_holds': {'human_review_conflict': 1, 'terminal_gt_below_min_confidence': 10, 'terminal_gt_source_not_selected': 32}}\nStarting best/verify.json\nbest/verify.json status 0 seconds 36.366\nbest {'estimation_mode': 'best_estimate', 'metric_cells': 3412, 'matching_cells': 3412, 'winners_matching_evaluation': 69, 'terminal_causes_matching_evaluation': 26, 'terminal_cause_estimates': {'sequence_cause_agrees_with_review': 3, 'unreviewed_point_sequence_cause': 32}, 'terminal_cause_holds': {'human_review_conflict': 1, 'terminal_gt_below_min_confidence': 7}}\nStarting shot-evidence.json\nshot-evidence.json status 0 seconds 10.667\nStarting postgres.log\npostgres.log status 0 seconds 35.78\nRemaining {'container': False, 'volume': False}"
    }
  ]
}
