## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・PR報告、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261208T025343Z_3bc3c0b83e1d_scene-store-restored-annotations",
      "name": "scene-store-restored-annotations",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 2446.36,
      "log": "[local path]",
      "log_excerpt": "clips\t69\npoints\t69\nball_events\t913\nserve_attempts\t94\nshot_hitter_estimates\t330\nshot_geometry_features\t330\nplayer_identity_maps\t276\nteam_pair_assignments\t253\nplayer_position_samples\t1580\npoint_outcome_gt_labels\t69\npoint_score_predictions\t0\nmetric_snapshots\t3412"
    },
    {
      "job_id": "20261208T025342Z_ed595ddc20e4_scene-store-single-clip-db-regressions",
      "name": "scene-store-single-clip-db-regressions",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 212.785,
      "log": "[local path]",
      "log_excerpt": "\ntests/integration/tennis_scene/analytics/test_identity_postgres.py ..... [ 13%]\n..                                                                       [ 18%]\ntests/integration/tennis_scene/analytics/test_ingest_postgres.py .....   [ 31%]\ntests/integration/tennis_scene/analytics/test_outcome_gt_postgres.py ... [ 39%]\n......                                                                   [ 55%]\ntests/integration/tennis_scene/analytics/test_statistics_postgres.py ... [ 63%]\n..                                                                       [ 68%]\nsrc/tennis_web/tests/test_read_api.py ........                           [ 89%]\nsrc/tennis_web/tests/test_sequence_api.py ....                           [100%]\n\n================== 38 passed, 5 warnings in 190.51s (0:03:10) =================="
    },
    {
      "job_id": "20261208T025342Z_69e7c472d586_scene-store-overlay-prepush",
      "name": "scene-store-overlay-prepush",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 266.656,
      "log": "[local path]",
      "log_excerpt": "..................                                                       [ 77%]\ntests/e2e/skills/test_knowledge_repro_paths.py .                         [ 77%]\ntests/e2e/development/test_precommit.py ...                              [ 78%]\ntests/e2e/agents_ops/test_runtime_generation.py .                        [ 78%]\ntests/e2e/development/test_license_documents.py ........................ [ 84%]\n.......                                                                  [ 85%]\ntests/e2e/development/test_readme_layout.py ............................ [ 92%]\n.....                                                                    [ 93%]\ntests/e2e/development/test_ci_test_lanes.py ............................ [100%]\n\n======================= 425 passed in 261.25s (0:04:21) ========================\nPre-push pytest exited 0 in 266.36s"
    }
  ]
}
