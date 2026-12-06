## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・CI待ち、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261206T075320Z_d4826d0ea283_frontend-3680",
      "name": "frontend-3680",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 247.083,
      "log": "[local path]",
      "log_excerpt": "lint passed  elapsed=13.20s\ntypes passed  elapsed=13.15s\nunit passed  elapsed=10.87s\ndemo-build passed  elapsed=20.52s\nstartup passed  elapsed=11.81s\ndemo-playwright passed  elapsed=49.43s\napi-build passed  elapsed=11.38s\napi-playwright passed  elapsed=116.63s"
    },
    {
      "job_id": "20261206T075320Z_6ce655046e1d_python-3680",
      "name": "python-3680",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 278.411,
      "log": "[local path]",
      "log_excerpt": "5.62s call     src/tennis_web/tests/test_read_api.py::test_read_api_rejects_a_saved_generation_after_geometry_changes[gt]\n5.32s call     src/tennis_web/tests/test_read_api.py::test_read_api_rejects_a_saved_generation_after_geometry_changes[hybrid]\n5.19s call     src/tennis_web/tests/test_sequence_api.py::test_reviewed_sequence_serves_the_same_point_as_analytics[two_openings_one_hold]\n0.91s call     tests/unit/tennis_scene/analytics/test_statistics.py::test_terminal_cause_counts_exclude_annotation_only_net\n0.85s call     tests/unit/tennis_scene/analytics/test_statistics.py::test_contact_conditions_and_score_deduplicate_at_different_units\n0.70s call     tests/unit/tennis_scene/analytics/test_statistics.py::test_shot_analysis_means_and_miss_types_share_the_requested_condition\n0.69s call     src/tennis_web/tests/test_read_api.py::test_logout_revokes_only_that_session_and_expiry_blocks_live_tokens\n0.67s call     tests/unit/tennis_scene/analytics/test_statistics.py::test_manual_boundary_outcomes[return_out-out_wide-A-sequence2-attempts2-rally2-False-False]\n0.63s call     tests/unit/tennis_scene/analytics/test_statistics_outcome_gt.py::test_gt_terminal_shot_is_outcome_dependent_even_with_observed_landing\n0.60s call     src/tennis_web/tests/test_read_api.py::test_web_migration_rolls_back_independently\n======================= 260 passed in 105.22s (0:01:45) ========================\nelapsed=110.49s"
    }
  ]
}
