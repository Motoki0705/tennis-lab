## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・PR報告、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261212T174023Z_33e2eaa587f9_issue-4510-strict",
      "name": "issue-4510-strict",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 1056.34,
      "log": "[local path]",
      "log_excerpt": "9117f86397612cd2ab230b2f383133ee856c3a63 strict cells 3304 held 2777 seconds 1047.71\nDB removed"
    },
    {
      "job_id": "20261212T174023Z_542459a01e0b_issue-4510-best",
      "name": "issue-4510-best",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 1062.611,
      "log": "[local path]",
      "log_excerpt": "9117f86397612cd2ab230b2f383133ee856c3a63 best cells 3304 held 2578 seconds 1054.65\nDB removed"
    },
    {
      "job_id": "20261212T174023Z_f27689bd422b_issue-4510-regression",
      "name": "issue-4510-regression",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 203.849,
      "log": "[local path]",
      "log_excerpt": "============================= slowest 10 durations =============================\n42.70s call     tests/integration/tennis_scene/analytics/test_statistics_postgres.py::test_geometry_reference_generation_persists_and_reads_s4_row_ids\n18.96s call     tests/integration/tennis_scene/analytics/test_statistics_postgres.py::test_statistics_cli_replays_counts_and_retraces_source_frames\n7.99s call     tests/integration/tennis_scene/analytics/test_identity_postgres.py::test_rebuilt_auto_link_uses_public_analytics_pipeline\n6.82s call     tests/integration/tennis_scene/analytics/test_identity_postgres.py::test_hybrid_pins_the_match_automatic_links\n5.00s call     tests/integration/tennis_scene/analytics/test_statistics_postgres.py::test_legacy_annotation_and_snapshots_survive_upgrade_and_regenerated_export\n4.78s call     tests/integration/tennis_scene/analytics/test_sequence_postgres.py::test_comparison_replay_and_statistics_ignore_replaced_scoring_references\n4.49s call     tests/integration/tennis_scene/analytics/test_sequence_postgres.py::test_sequence_comparison_scope_uses_the_same_cells_and_evidence\n3.48s call     tests/integration/tennis_scene/analytics/test_sequence_postgres.py::test_sequence_keeps_attempt_alternatives_and_audits_the_terminal_link\n3.39s call     tests/integration/tennis_scene/analytics/test_statistics_postgres.py::test_unprovable_legacy_events_require_a_new_ingest\n2.99s call     tests/integration/tennis_scene/analytics/test_identity_postgres.py::test_identity_cli_keeps_canonical_attempts_and_frame_evidence\n================== 32 passed, 4 warnings in 131.39s (0:02:11) =================="
    },
    {
      "job_id": "20261212T174024Z_b0a0191052e0_issue-4510-prepush",
      "name": "issue-4510-prepush",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 275.178,
      "log": "[local path]",
      "log_excerpt": "..............................                                           [ 58%]\ntests/unit/utils/configuration/test_audit.py ......                      [ 60%]\ntests/unit/utils/configuration/test_contracts.py ....................... [ 68%]\n.....................                                                    [ 76%]\ntests/e2e/tennis_scene/test_preflight_cli.py .                           [ 76%]\ntests/e2e/development/test_license_documents.py ........................ [ 85%]\n.......                                                                  [ 88%]\ntests/e2e/development/test_readme_layout.py ............................ [ 98%]\n.....                                                                    [100%]\n\n======================= 275 passed in 269.10s (0:04:29) ========================\nPre-push pytest exited 0 in 274.50s"
    }
  ]
}
