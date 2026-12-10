## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・PR報告、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261208T003026Z_da65b3593103_scene-store-accepted-head-web",
      "name": "scene-store-accepted-head-web",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 244.129,
      "log": "[local path]",
      "log_excerpt": "clips\t69\npoints\t69\nball_events\t913\nserve_attempts\t94\nshot_hitter_estimates\t330\nshot_geometry_features\t330\nplayer_identity_maps\t276\nteam_pair_assignments\t253\nplayer_position_samples\t1580\npoint_outcome_gt_labels\t69\npoint_score_predictions\t0\nmetric_snapshots\t3412"
    },
    {
      "job_id": "20261208T003026Z_f5fdd5926090_scene-store-ingest-option-regressions",
      "name": "scene-store-ingest-option-regressions",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 177.588,
      "log": "[local path]",
      "log_excerpt": "plugins: cov-7.1.0, hydra-core-1.3.6, anyio-4.13.0, xdist-3.8.0\ncollected 47 items\n\ntests/integration/tennis_scene/analytics/test_sequence_postgres.py ..... [ 10%]\n...............                                                          [ 42%]\ntests/integration/tennis_scene/analytics/test_auto_postgres.py ......... [ 61%]\n.                                                                        [ 63%]\ntests/integration/tennis_scene/analytics/test_ingest_postgres.py .....   [ 74%]\nsrc/tennis_web/tests/test_read_api.py ........                           [ 91%]\nsrc/tennis_web/tests/test_sequence_api.py ....                           [100%]\n\n================== 47 passed, 2 warnings in 158.28s (0:02:38) =================="
    },
    {
      "job_id": "20261208T003026Z_f1a635c94a39_scene-store-accepted-head-prepush",
      "name": "scene-store-accepted-head-prepush",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 256.43,
      "log": "[local path]",
      "log_excerpt": "..................                                                       [ 77%]\ntests/e2e/skills/test_knowledge_repro_paths.py .                         [ 77%]\ntests/e2e/development/test_precommit.py ...                              [ 78%]\ntests/e2e/agents_ops/test_runtime_generation.py .                        [ 78%]\ntests/e2e/development/test_license_documents.py ........................ [ 84%]\n.......                                                                  [ 85%]\ntests/e2e/development/test_readme_layout.py ............................ [ 92%]\n.....                                                                    [ 93%]\ntests/e2e/development/test_ci_test_lanes.py ............................ [100%]\n\n======================= 425 passed in 251.47s (0:04:11) ========================\nPre-push pytest exited 0 in 256.25s"
    }
  ]
}
