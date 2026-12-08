## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・PR報告、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261207T230124Z_2a522cf1273d_scene-store-native-cpu-regressions",
      "name": "scene-store-native-cpu-regressions",
      "state": "failed",
      "exit_code": 1,
      "duration_seconds": 43.359,
      "log": "[local path]",
      "log_excerpt": "E       ModuleNotFoundError: No module named 'src.tennis_scene.analytics.point_outcome.sequence.meiji'\ntests/support/module_process.py:37: AssertionError\ntests/unit/tennis_scene/generate_dataset/test_pseudo_annotation.py:192: AssertionError\nFAILED tests/unit/tennis_scene/analytics/comparison/test_comparison.py::test_frozen_release_rejects_mismatched_pin_and_overlapping_clip_boundaries\nFAILED tests/unit/tennis_scene/analytics/comparison/test_comparison.py::test_fixed_comparison_cli_validates_input_kinds_before_reading\nFAILED tests/unit/tennis_scene/analytics/facts/test_audit.py::test_cli_requires_test_scoring_to_be_explicit\nFAILED tests/unit/tennis_scene/analytics/point_outcome/test_ground_truth.py::test_loader_checks_the_service_transition[first-fault]\nFAILED tests/unit/tennis_scene/analytics/point_outcome/test_ground_truth.py::test_loader_checks_the_service_transition[second-let]\nFAILED tests/unit/tennis_scene/analytics/point_outcome/sequence/test_baseline.py::test_joint_reference_changes_only_scoring_and_development_omits_test\nFAILED tests/unit/tennis_scene/generate_dataset/test_pseudo_annotation.py::test_config_is_content_addressed_and_the_export_stays_immutable\nERROR tests/unit/tennis_scene/analytics/test_auto_window_inputs.py - ImportEr...\n=================== 7 failed, 912 passed, 1 error in 40.11s ===================="
    },
    {
      "job_id": "20261207T230301Z_8a2b1efcc091_scene-store-db-affected-regressions",
      "name": "scene-store-db-affected-regressions",
      "state": "failed",
      "exit_code": 1,
      "duration_seconds": 191.219,
      "log": "[local path]",
      "log_excerpt": "=================================== FAILURES ===================================\n        error = _call(capsys, [*arguments, \"d\" * 64], expected=1)\n        assert \"Identity manifest SHA-256\" in error or \"manifest SHA-256 mismatch\" in error\nE       AssertionError: analytics: 'local_player_index'\ntests/integration/tennis_scene/analytics/test_identity_postgres.py:33: AssertionError\n        error = _call(\n        assert \"Match manifest SHA-256 mismatch\" in error\nFAILED tests/integration/tennis_scene/analytics/test_identity_postgres.py::test_identity_cli_keeps_canonical_attempts_and_frame_evidence\nFAILED tests/integration/tennis_scene/analytics/test_identity_postgres.py::test_rebuilt_auto_link_uses_public_analytics_pipeline\n============= 2 failed, 27 passed, 4 warnings in 121.05s (0:02:01) ============="
    },
    {
      "job_id": "20261207T230346Z_9d6d81e6c5d5_scene-store-web-acceptance-api",
      "name": "scene-store-web-acceptance-api",
      "state": "failed",
      "exit_code": 1,
      "duration_seconds": 270.089,
      "log": "[local path]",
      "log_excerpt": "local_jobs: waiting for local resources (memory_mib: 22692 reserved + 5500 requested > 26741 limit)\nEvidence directory build.c4q98R9L"
    },
    {
      "job_id": "20261207T230856Z_a3399453db5f_scene-store-native-web-db-regressions",
      "name": "scene-store-native-web-db-regressions",
      "state": "failed",
      "exit_code": 1,
      "duration_seconds": 55.382,
      "log": "[local path]",
      "log_excerpt": "FAILED src/tennis_web/tests/test_read_api.py::test_invitation_and_scoped_point_and_media_access\nFAILED src/tennis_web/tests/test_read_api.py::test_read_api_rejects_a_saved_generation_after_geometry_changes[gt]\nFAILED src/tennis_web/tests/test_read_api.py::test_read_api_rejects_a_saved_generation_after_geometry_changes[hybrid]\nFAILED src/tennis_web/tests/test_sequence_api.py::test_reviewed_sequence_serves_the_same_point_as_analytics[linked_point]\nFAILED src/tennis_web/tests/test_sequence_api.py::test_reviewed_sequence_serves_the_same_point_as_analytics[two_openings_one_hold]\nFAILED src/tennis_web/tests/test_sequence_api.py::test_reviewed_sequence_serves_the_same_point_as_analytics[server_conflict]\nFAILED src/tennis_web/tests/test_sequence_api.py::test_read_api_selects_c16_by_each_matches_digest\nFAILED tests/integration/tennis_scene/analytics/test_sequence_postgres.py::test_comparison_replay_and_statistics_ignore_replaced_scoring_references\nFAILED tests/integration/tennis_scene/analytics/test_sequence_postgres.py::test_development_reader_cannot_select_held_out_reference\nFAILED tests/integration/tennis_scene/analytics/test_sequence_postgres.py::test_assessment_refuses_changed_db_transition_with_original_generation\nFAILED tests/integration/tennis_scene/analytics/test_sequence_postgres.py::test_c15_held_window_contacts_survive_statistics_and_evidence\n======================== 12 failed, 21 passed in 43.20s ========================"
    },
    {
      "job_id": "20261207T231023Z_40ebb6a76027_scene-store-current-analytics-unit",
      "name": "scene-store-current-analytics-unit",
      "state": "failed",
      "exit_code": 1,
      "duration_seconds": 41.566,
      "log": "[local path]",
      "log_excerpt": "    self.error(_('the following arguments are required: %s') %\n/home/kamimura/.local/share/uv/python/cpython-3.11.15-linux-x86_64-gnu/lib/python3.11/argparse.py:2640: in error\n    self.exit(2, _('%(prog)s: error: %(message)s\\n') % args)\nself = ArgumentParser(prog='-c facts audit', usage=None, description=None, formatter_class=<class 'argparse.HelpFormatter'>, conflict_handler='error', add_help=True)\nmessage = '-c facts audit: error: the following arguments are required: --match-directory[local path]'\n-c facts audit: error: the following arguments are required: --match-directory[local path] AssertionError\nFAILED tests/unit/tennis_scene/analytics/point_outcome/test_ground_truth.py::test_loader_checks_the_service_transition[first-fault]\nFAILED tests/unit/tennis_scene/analytics/point_outcome/test_ground_truth.py::test_loader_checks_the_service_transition[second-let]\nFAILED tests/unit/tennis_scene/analytics/facts/test_audit.py::test_cli_requires_test_scoring_to_be_explicit\nFAILED tests/unit/tennis_scene/generate_dataset/test_pseudo_annotation.py::test_config_is_content_addressed_and_the_export_stays_immutable\n======================== 4 failed, 914 passed in 38.15s ========================"
    }
  ]
}
