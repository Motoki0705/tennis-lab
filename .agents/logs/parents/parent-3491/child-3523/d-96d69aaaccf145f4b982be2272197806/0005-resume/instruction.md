## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・CI待ち、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261205T064327Z_02f00fe2d9e8_i3523-review-e012-parity",
      "name": "i3523-review-e012-parity",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 621.866,
      "log": "[local path]",
      "log_excerpt": "      \"expected\": \"4622249149406a099120feec64c0965819eadfacaf27c560c7dfbeeeb50957f2\",\n      \"matched\": true,\n      \"matched_conditions\": {\n        \"match_complete\": 14,\n        \"unconstrained\": 14\n      },\n      \"observed\": \"4622249149406a099120feec64c0965819eadfacaf27c560c7dfbeeeb50957f2\",\n      \"reference_points\": 11,\n      \"saved_sha256\": \"d883dee6978873d0c82696ba2214994e86c9215e6a7c876b86210bb7fa26da91\"\n    }\n  }\n}"
    },
    {
      "job_id": "20261205T064327Z_36695836b9bf_i3523-review-c21-bounded",
      "name": "i3523-review-c21-bounded",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 327.595,
      "log": "[local path]",
      "log_excerpt": "./src/tennis_scene/analytics/db/migrations/env.py:30: SAWarning: Can't validate argument 'dialect_options'; can't locate any SQLAlchemy dialect named 'dialect'\n  context.run_migrations()\n6ecea93541805e131b234158d5da1115fe2787fcd83f356d75b051c06c415b1d  ./outputs/e012-adoption/c21-bounded_single_point/statistics.json\n43756229f8b8f91f399e2b780323312a25ed998bed004879f1ee246bd577552b  ./outputs/e012-adoption/c21-bounded_single_point/ingest.json\nd66024a14171e03650c450fe139dc0998dd22cda62269b769d5865ec087b4938  ./outputs/e012-adoption/c21-bounded_single_point/export.json\n{\n  \"ingest_run_id\": 1,\n  \"match_context_id\": 1,\n  \"result_sha256\": \"647506697e86eaf7a81d105910bfe95c15e74f6a1f99e7b9e3b8c9372f2280a2\",\n  \"sequence_run_id\": 1\n}\n17.12 (Debian 17.12-1.pgdg13+1)"
    },
    {
      "job_id": "20261205T064327Z_d023a6bebf87_i3523-review-c21-legacy",
      "name": "i3523-review-c21-legacy",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 327.66,
      "log": "[local path]",
      "log_excerpt": "./src/tennis_scene/analytics/db/migrations/env.py:30: SAWarning: Can't validate argument 'dialect_options'; can't locate any SQLAlchemy dialect named 'dialect'\n  context.run_migrations()\n390c0817ca2e3eaedc6bba81f579ca28ccfb204cecca1d150ed7524c973b82dd  ./outputs/e012-adoption/c21-legacy/statistics.json\n3bda5f5c9ded28e1b2d6843e04ef2fddabaad4718b3a0e6bc4ae3a6eced8a288  ./outputs/e012-adoption/c21-legacy/ingest.json\ndbf342a1479b80a0ffaab3d2845ebbd59d3055a84a59bcdb0c83774673207471  ./outputs/e012-adoption/c21-legacy/export.json\n{\n  \"ingest_run_id\": 1,\n  \"match_context_id\": 1,\n  \"result_sha256\": \"d1ad10bb07aad1e0e2602d11d328a148e470f4a07c625692a18dd7609bb00038\",\n  \"sequence_run_id\": 1\n}\n17.12 (Debian 17.12-1.pgdg13+1)"
    },
    {
      "job_id": "20261205T064327Z_381275feaa00_i3523-review-fixed-records",
      "name": "i3523-review-fixed-records",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 162.353,
      "log": "[local path]",
      "log_excerpt": "}\nad038a0f3146e8cd0152c34d22c0e18071f65fbded57f40a3076247ee6723869  ./outputs/e012-adoption/fixed/c22-plan.json\n============================= test session starts ==============================\nplatform linux -- Python 3.11.15, pytest-9.2.0, pluggy-1.6.0\nrootdir: [local path] pyproject.toml\nplugins: cov-7.1.0, hydra-core-1.3.6, anyio-4.13.0, xdist-3.8.0\ncreated: 4/4 workers\n4 workers [43 items]\n\n...........................................                              [100%]\n============================= 43 passed in 20.41s =============================="
    },
    {
      "job_id": "20261205T064327Z_0b7da1d6c6a5_i3523-review-c23-control",
      "name": "i3523-review-c23-control",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 233.692,
      "log": "[local path]",
      "log_excerpt": "Traceback (most recent call last):\n  File \"./knowledge/runs/run-i3449-sequence-error-propagation/control_parity.py\", line 567, in <module>\n  File \"./knowledge/runs/run-i3449-sequence-error-propagation/control_parity.py\", line 563, in main\n  File \"./knowledge/runs/run-i3449-sequence-error-propagation/control_parity.py\", line 444, in compare_controls\n    raise ValueError(\"Unedited C21 projection differs from its fixed hash\")\nValueError: Unedited C21 projection differs from its fixed hash"
    },
    {
      "job_id": "20261205T064327Z_ada88fc8e4bb_i3523-review-prepush",
      "name": "i3523-review-prepush",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 314.812,
      "log": "[local path]",
      "log_excerpt": "tests/unit/utils/configuration/test_audit.py ......                      [ 62%]\ntests/unit/utils/configuration/test_contracts.py ....................... [ 70%]\n.....................                                                    [ 77%]\ntests/e2e/tennis_scene/test_preflight_cli.py .                           [ 77%]\ntests/e2e/skills/test_knowledge_repro_paths.py .                         [ 78%]\ntests/e2e/development/test_license_documents.py ........................ [ 86%]\n.......                                                                  [ 88%]\ntests/e2e/development/test_readme_layout.py ............................ [ 98%]\n.....                                                                    [100%]\n\n======================= 291 passed in 308.06s (0:05:08) ========================\nPre-push pytest exited 0 in 314.60s"
    }
  ]
}
