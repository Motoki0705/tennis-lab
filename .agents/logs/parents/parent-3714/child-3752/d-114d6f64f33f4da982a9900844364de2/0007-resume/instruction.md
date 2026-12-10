## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・PR報告、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261207T152047Z_2f84f59c13d7_issue-3752-importlib-regression",
      "name": "issue-3752-importlib-regression",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 258.624,
      "log": "[local path]",
      "log_excerpt": "============================= slowest 10 durations =============================\n30.55s call     src/tennis_web/tests/test_sequence_api.py::test_reviewed_sequence_serves_the_same_point_as_analytics[linked_point]\n21.26s call     tests/integration/tennis_scene/analytics/test_statistics_postgres.py::test_statistics_cli_replays_counts_and_retraces_source_frames\n18.48s call     tests/integration/tennis_scene/analytics/test_statistics_postgres.py::test_geometry_reference_generation_persists_and_reads_s4_row_ids\n15.19s call     src/tennis_web/tests/test_read_api.py::test_read_api_uses_saved_generation_and_resolves_ends\n14.90s call     src/tennis_web/tests/test_sequence_api.py::test_reviewed_sequence_serves_the_same_point_as_analytics[server_conflict]\n14.73s call     tests/integration/tennis_scene/analytics/test_postgres.py::test_cli_query_and_scoped_exports_agree_with_the_persisted_rows\n14.62s call     src/tennis_web/tests/test_read_api.py::test_invitation_and_scoped_point_and_media_access\n14.30s call     tests/integration/tennis_scene/analytics/test_auto_postgres.py::test_auto_cli_accepts_unmodified_pipeline_sidecars_without_gt\n9.20s call     tests/unit/tennis_scene/analytics/point_outcome/sequence/test_degradation.py::test_eligibility_draw_and_both_methods_finish_before_reference_read\n8.93s call     tests/integration/tennis_scene/analytics/test_identity_postgres.py::test_rebuilt_auto_link_uses_public_analytics_pipeline\n1030 passed, 9 warnings in 253.11s (0:04:13)"
    },
    {
      "job_id": "20261207T152048Z_cdceac230af5_issue-3752-ledger-web-prepush",
      "name": "issue-3752-ledger-web-prepush",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 343.488,
      "log": "[local path]",
      "log_excerpt": "..................                                                       [ 76%]\ntests/e2e/skills/test_knowledge_repro_paths.py .                         [ 77%]\ntests/e2e/development/test_precommit.py ...                              [ 77%]\ntests/e2e/agents_ops/test_runtime_generation.py .                        [ 77%]\ntests/e2e/development/test_license_documents.py ........................ [ 83%]\n.......                                                                  [ 85%]\ntests/e2e/development/test_readme_layout.py ............................ [ 92%]\n.....                                                                    [ 93%]\ntests/e2e/development/test_ci_test_lanes.py ............................ [100%]\n\n======================= 418 passed in 337.56s (0:05:37) ========================\nPre-push pytest exited 0 in 343.25s"
    },
    {
      "job_id": "20261207T152048Z_c60b689bc3ba_issue-3752-isolated-v6-web",
      "name": "issue-3752-isolated-v6-web",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 604.348,
      "log": "[local path]",
      "log_excerpt": "✔ a broken analysis tab registration fails loudly (0.724505ms)\n✔ every registered feature has a page, and one without a page fails (0.752037ms)\n✔ a broken feature registration fails loudly (0.564974ms)\n✔ coverage and zone cells that disagree with complete position rows are errors (1.318623ms)\n✔ independently deserialized match and endpoint payloads agree, while stale and partial results fail (75.050374ms)\n✔ an older generation may lack serve cells entirely, but partial definitions are an error (1.424553ms)\n✔ point references, duplicate IDs and inconsistent missing reasons fail with the field named (11.119457ms)\n✔ a partial shot analysis fails instead of drawing empty charts (20.273937ms)\n✔ panel groups get their own visibility back even when a draw fails (1.261486ms)\n✔ prepareTrajectories rejects caller errors (1.140056ms)\nℹ fail 0\n  ✓  1 [pc] › tests/browser/screens.spec.ts:92:3 › strokes renders without console errors (5.6s)"
    },
    {
      "job_id": "20261207T152048Z_c1e02faf390d_issue-3752-isolated-legacy-auto",
      "name": "issue-3752-isolated-legacy-auto",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 97.446,
      "log": "[local path]",
      "log_excerpt": "Traceback (most recent call last):\npydantic_core._pydantic_core.ValidationError: 1 validation error for ShotTrajectory\n    For further information visit https://errors.pydantic.dev/2.14/v/string_type\nTraceback (most recent call last):\npydantic_core._pydantic_core.ValidationError: 1 validation error for ShotTrajectory\n    For further information visit https://errors.pydantic.dev/2.14/v/string_type"
    },
    {
      "job_id": "20261207T152049Z_6ba2f7ef2fc2_issue-3752-knowledge-final-repro",
      "name": "issue-3752-knowledge-final-repro",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 470.228,
      "log": "[local path]",
      "log_excerpt": "sha256=91985acac5a05c7986ec8707199aa4e9472054497ade40ab2c3bf784713675c6\nannotated_sequence 3304 cells 23511 resolved practical samples\nannotated_sequence 3304 cells 39182 resolved practical samples\nsha256=5093d2a5d75c3e34f5c9d6c733a6879b1486eb75f25bf8072cd584d92de4057b\nsha256=d9c213f1a0ba27a565ca8c43d3e34a832067d79c5997856b034e5f6b6b14879d\nsha256=a2ca175f71c108f90e210f7233a1a26f02ca87b6c31a0abea30edca2d5d1f9a9\nsha256=ffd4b9b5d63bf1a650b720a506ed51f0cb96e2c1c8626a891e5062ed377591ed\nsha256=9a92d2e96e7fc47d3766326488630d0e809cde9467e35f29c3ea7297853d07cf\nsha256=46184df177416e6c6b98f6220ae6411861b9825abf5f4d7223bc0e592e6ab66a\nauto 3344 cells 2806 resolved practical samples\nauto 3344 cells 18956 resolved practical samples\n10,060 strict cells, three audits and practical comparisons match the recorded digests"
    },
    {
      "job_id": "20261207T152049Z_cc42f6c85317_issue-3752-knowledge-final-checks",
      "name": "issue-3752-knowledge-final-checks",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 107.148,
      "log": "[local path]",
      "log_excerpt": "915 nodes (857 run, 58 group) in [local path] — 0 error(s), 0 warning(s)."
    }
  ]
}
