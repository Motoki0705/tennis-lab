## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・PR報告、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261207T182535Z_135e376e9af7_annotation-prepush-final",
      "name": "annotation-prepush-final",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 267.287,
      "log": "[local path]",
      "log_excerpt": "..................                                                       [ 77%]\ntests/e2e/skills/test_knowledge_repro_paths.py .                         [ 77%]\ntests/e2e/development/test_precommit.py ...                              [ 78%]\ntests/e2e/agents_ops/test_runtime_generation.py .                        [ 78%]\ntests/e2e/development/test_license_documents.py ........................ [ 84%]\n.......                                                                  [ 85%]\ntests/e2e/development/test_readme_layout.py ............................ [ 92%]\n.....                                                                    [ 93%]\ntests/e2e/development/test_ci_test_lanes.py ............................ [100%]\n\n======================= 425 passed in 262.60s (0:04:22) ========================\nPre-push pytest exited 0 in 267.09s"
    },
    {
      "job_id": "20261207T182535Z_7fa72e43052b_annotation-web-input-proof",
      "name": "annotation-web-input-proof",
      "state": "failed",
      "exit_code": 1,
      "duration_seconds": 310.061,
      "log": "[local path]",
      "log_excerpt": ">           raise ValueError(\"C16 court observations disagree with the stored match scope\")\nE           ValueError: C16 court observations disagree with the stored match scope\nsrc/tennis_scene/analytics/player_observations/court_ends.py:136: ValueError\nFAILED src/tennis_web/tests/test_sequence_api.py::test_reviewed_sequence_serves_the_same_point_as_analytics[linked_point]\nFAILED src/tennis_web/tests/test_sequence_api.py::test_reviewed_sequence_serves_the_same_point_as_analytics[two_openings_one_hold]\nFAILED src/tennis_web/tests/test_sequence_api.py::test_reviewed_sequence_serves_the_same_point_as_analytics[server_conflict]\n========================= 3 failed, 8 passed in 53.30s ========================="
    },
    {
      "job_id": "20261207T182535Z_ed0526870626_annotation-record-verify",
      "name": "annotation-record-verify",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 58.13,
      "log": "[local path]",
      "log_excerpt": "919 nodes (861 run, 58 group) in [local path] — 0 error(s), 0 warning(s)."
    },
    {
      "job_id": "20261207T182535Z_6963d2217af1_annotation-affected-final",
      "name": "annotation-affected-final",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 69.861,
      "log": "[local path]",
      "log_excerpt": "============================= slowest 10 durations =============================\n11.39s call     tests/integration/tennis_scene/test_annotated_sequence.py::test_ablation_keeps_references_out_of_player_and_graph_inference\n7.47s call     tests/unit/tennis_scene/analytics/point_outcome/sequence/test_baseline.py::test_joint_reference_changes_only_scoring_and_development_omits_test\n7.28s call     tests/unit/tennis_scene/analytics/point_outcome/sequence/test_degradation.py::test_eligibility_draw_and_both_methods_finish_before_reference_read\n5.66s call     tests/integration/tennis_scene/test_event_detection_cache.py::test_event_cache_tracks_sources_and_settings_and_keeps_computation_commit[refiner]\n4.93s call     tests/integration/tennis_scene/test_event_detection_cache.py::test_event_cache_tracks_sources_and_settings_and_keeps_computation_commit[annotation]\n4.57s call     tests/integration/tennis_scene/test_event_detection_cache.py::test_event_cache_tracks_sources_and_settings_and_keeps_computation_commit[rule]\n3.57s call     tests/unit/tennis_scene/analytics/outcome_gt/test_auto_boundary.py::test_auto_entries_exist_and_never_import_the_outcome_gt\n2.25s call     tests/integration/tennis_scene/test_external_ball_update.py::test_external_ball_swaps_both_pointers_and_reuses_the_saved_scene[saved]\n2.02s call     tests/integration/tennis_scene/test_external_ball_update.py::test_external_ball_cli_validates_paths_before_publishing\n2.01s call     tests/integration/tennis_scene/test_external_ball_update.py::test_external_ball_swaps_both_pointers_and_reuses_the_saved_scene[saved_v3]\n======================= 1229 passed in 66.27s (0:01:06) ========================"
    }
  ]
}
