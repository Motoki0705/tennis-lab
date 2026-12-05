## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・CI待ち、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261205T151428Z_e14f105afe42_postgres-3610-downgrade",
      "name": "postgres-3610-downgrade",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 184.026,
      "log": "[local path]",
      "log_excerpt": "4.96s call     tests/integration/tennis_scene/analytics/test_postgres.py::test_cli_query_and_scoped_exports_agree_with_the_persisted_rows\n4.93s call     tests/integration/tennis_scene/analytics/test_outcome_gt_postgres.py::test_medium_gt_reference_policy_persists_and_retraces_the_label\n4.73s call     tests/integration/tennis_scene/analytics/test_sequence_postgres.py::test_sequence_comparison_scope_uses_the_same_cells_and_evidence\n4.62s call     tests/integration/tennis_scene/analytics/test_sequence_postgres.py::test_comparison_replay_and_statistics_ignore_replaced_scoring_references\n4.34s call     tests/integration/tennis_scene/analytics/test_auto_postgres.py::test_detector_window_release_uses_observed_boundaries_and_scene_v2\n4.13s call     tests/integration/tennis_scene/analytics/test_auto_postgres.py::test_observed_rule_point_conflict_interrupts_auto_score_ledger\n4.03s call     tests/integration/tennis_scene/analytics/test_identity_postgres.py::test_hybrid_pins_detached_auto_links_for_native_annotated_release\n3.70s call     tests/integration/tennis_scene/analytics/test_sequence_postgres.py::test_c15_held_window_contacts_survive_statistics_and_evidence\n3.51s call     tests/integration/tennis_scene/analytics/test_auto_postgres.py::test_model_stream_is_registered_in_its_own_input_scope\n================== 73 passed, 8 warnings in 165.90s (0:02:45) ==================\nDisposable postgres stopped. Checking pre-existing containers.\nPre-existing container state, mounts and ports matched (16 containers)."
    },
    {
      "job_id": "20261205T151432Z_07f135727053_prepush-3610-downgrade",
      "name": "prepush-3610-downgrade",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 305.14,
      "log": "[local path]",
      "log_excerpt": "..............................                                           [ 60%]\ntests/unit/utils/configuration/test_audit.py ......                      [ 62%]\ntests/unit/utils/configuration/test_contracts.py ....................... [ 70%]\n.....................                                                    [ 77%]\ntests/e2e/tennis_scene/test_preflight_cli.py .                           [ 77%]\ntests/e2e/development/test_license_documents.py ........................ [ 86%]\n.......                                                                  [ 88%]\ntests/e2e/development/test_readme_layout.py ............................ [ 98%]\n.....                                                                    [100%]\n\n======================= 290 passed in 298.52s (0:04:58) ========================\nPre-push pytest exited 0 in 304.92s"
    }
  ]
}
