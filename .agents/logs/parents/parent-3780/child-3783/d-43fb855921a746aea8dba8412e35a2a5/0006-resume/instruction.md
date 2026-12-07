## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・PR報告、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261207T183304Z_11f7c3c0bb14_annotation-web-isolated",
      "name": "annotation-web-isolated",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 265.514,
      "log": "[local path]",
      "log_excerpt": "      \"raw_changed_columns\": {}\n    }\n  }\n}\n5.62s call     tests/integration/tennis_scene/analytics/test_outcome_gt_postgres.py::test_statistics_record_the_run_policy_and_trace_gt_labels\n4.92s call     src/tennis_web/tests/test_sequence_api.py::test_reviewed_sequence_serves_the_same_point_as_analytics[two_openings_one_hold]\n4.34s call     tests/integration/tennis_scene/analytics/test_outcome_gt_postgres.py::test_medium_gt_reference_policy_persists_and_retraces_the_label\n0.82s setup    tests/integration/tennis_scene/analytics/test_outcome_gt_postgres.py::test_medium_gt_reference_policy_persists_and_retraces_the_label\n0.59s setup    tests/integration/tennis_scene/analytics/test_outcome_gt_postgres.py::test_store_is_idempotent_and_rejects_tampered_or_conflicting_gt\n0.58s setup    tests/integration/tennis_scene/analytics/test_outcome_gt_postgres.py::test_store_schema_keeps_drafts_out_of_manual_review[draft_with_human_reviewer]\n0.55s setup    tests/integration/tennis_scene/analytics/test_outcome_gt_postgres.py::test_store_schema_keeps_drafts_out_of_manual_review[manual_kind]\n======================== 11 passed in 67.31s (0:01:07) ========================="
    },
    {
      "job_id": "20261207T183304Z_a2fe5a854b55_annotation-record-final",
      "name": "annotation-record-final",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 53.689,
      "log": "[local path]",
      "log_excerpt": "919 nodes (861 run, 58 group) in [local path] — 0 error(s), 0 warning(s)."
    }
  ]
}
