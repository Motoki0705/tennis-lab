## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・PR報告、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261208T001558Z_2d35de7f265d_scene-store-final-web-candidate",
      "name": "scene-store-final-web-candidate",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 248.933,
      "log": "[local path]",
      "log_excerpt": "clips\t69\npoints\t69\nball_events\t913\nserve_attempts\t94\nshot_hitter_estimates\t330\nshot_geometry_features\t330\nplayer_identity_maps\t276\nteam_pair_assignments\t253\nplayer_position_samples\t1580\npoint_outcome_gt_labels\t69\npoint_score_predictions\t0\nmetric_snapshots\t3412"
    },
    {
      "job_id": "20261208T001558Z_947ff9cbebc7_scene-store-final-three-configurations",
      "name": "scene-store-final-three-configurations",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 666.694,
      "log": "[local path]",
      "log_excerpt": "}\n   1494 annotated_sequence/qa/train.jsonl\n    400 annotated_sequence/qa/val.jsonl\n   1894 total\n{\n  \"mode\": \"auto\",\n  \"clips\": 69,\n  \"cells\": 3304\n}\n    807 auto/qa/train.jsonl\n    224 auto/qa/val.jsonl\n   1031 total"
    },
    {
      "job_id": "20261208T001558Z_b7a8817699d2_scene-store-final-postgres-regressions",
      "name": "scene-store-final-postgres-regressions",
      "state": "failed",
      "exit_code": 1,
      "duration_seconds": 271.962,
      "log": "[local path]",
      "log_excerpt": "tests/integration/tennis_scene/analytics/test_sequence_postgres.py:1195: AssertionError\nE       AssertionError: assert 'uses the adopted match observations' in 'analytics: Required input path does not exist for tennis_scene.analytics.ingest.match_directory: ./match_001.\\n'\ntests/integration/tennis_scene/analytics/test_sequence_postgres.py:1195: AssertionError\nE       AssertionError: assert 'Specify --sequence-terminal-mode and --sequence-rules' in 'analytics: Required input path does not exist for tennis_scene.analytics.ingest.match_directory: ./match_001.\\n'\ntests/integration/tennis_scene/analytics/test_sequence_postgres.py:1195: AssertionError\nE       AssertionError: assert 'Specify --sequence-terminal-mode and --sequence-rules' in 'analytics: Required input path does not exist for tennis_scene.analytics.ingest.match_directory: ./match_001.\\n'\ntests/integration/tennis_scene/analytics/test_sequence_postgres.py:1195: AssertionError\nFAILED tests/integration/tennis_scene/analytics/test_sequence_postgres.py::test_sequence_ingest_rejects_incompatible_inputs[options0-uses the adopted match observations]\nFAILED tests/integration/tennis_scene/analytics/test_sequence_postgres.py::test_sequence_ingest_rejects_incompatible_inputs[options1-uses the adopted match observations]\nFAILED tests/integration/tennis_scene/analytics/test_sequence_postgres.py::test_sequence_ingest_rejects_incompatible_inputs[options2-Specify --sequence-terminal-mode and --sequence-rules]\nFAILED tests/integration/tennis_scene/analytics/test_sequence_postgres.py::test_sequence_ingest_rejects_incompatible_inputs[options3-Specify --sequence-terminal-mode and --sequence-rules]\n============= 4 failed, 73 passed, 5 warnings in 247.60s (0:04:07) ============="
    },
    {
      "job_id": "20261208T001558Z_dfc95ec802b5_scene-store-final-committed-prepush",
      "name": "scene-store-final-committed-prepush",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 263.708,
      "log": "[local path]",
      "log_excerpt": "..................                                                       [ 77%]\ntests/e2e/skills/test_knowledge_repro_paths.py .                         [ 77%]\ntests/e2e/development/test_precommit.py ...                              [ 78%]\ntests/e2e/agents_ops/test_runtime_generation.py .                        [ 78%]\ntests/e2e/development/test_license_documents.py ........................ [ 84%]\n.......                                                                  [ 85%]\ntests/e2e/development/test_readme_layout.py ............................ [ 92%]\n.....                                                                    [ 93%]\ntests/e2e/development/test_ci_test_lanes.py ............................ [100%]\n\n======================= 425 passed in 258.81s (0:04:18) ========================\nPre-push pytest exited 0 in 263.53s"
    }
  ]
}
