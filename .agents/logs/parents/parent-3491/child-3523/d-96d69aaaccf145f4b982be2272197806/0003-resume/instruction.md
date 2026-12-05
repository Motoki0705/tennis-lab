## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・CI待ち、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261205T051437Z_cb3f662aafb2_i3523-final-e012-parity",
      "name": "i3523-final-e012-parity",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 509.408,
      "log": "[local path]",
      "log_excerpt": "      \"expected\": \"4622249149406a099120feec64c0965819eadfacaf27c560c7dfbeeeb50957f2\",\n      \"matched\": true,\n      \"matched_conditions\": {\n        \"match_complete\": 14,\n        \"unconstrained\": 14\n      },\n      \"observed\": \"4622249149406a099120feec64c0965819eadfacaf27c560c7dfbeeeb50957f2\",\n      \"reference_points\": 11,\n      \"saved_sha256\": \"d883dee6978873d0c82696ba2214994e86c9215e6a7c876b86210bb7fa26da91\"\n    }\n  }\n}"
    },
    {
      "job_id": "20261205T051437Z_89da0487b7c8_i3523-final-c21-bounded",
      "name": "i3523-final-c21-bounded",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 109.859,
      "log": "[local path]",
      "log_excerpt": "./src/tennis_scene/analytics/db/migrations/env.py:30: SAWarning: Can't validate argument 'dialect_options'; can't locate any SQLAlchemy dialect named 'dialect'\n  context.run_migrations()\n560d257d367539665fa747d8bba5b9ea9ccf2a14ba68592b3c2745e40734eacc  ./outputs/e012-adoption/c21-bounded_single_point/statistics.json\ne4789ce5745a233f8ac898cec11ca419755e4f27df0f9c624fa0c059785393e6  ./outputs/e012-adoption/c21-bounded_single_point/ingest.json\n02d65b053670120baf94942fcfb0dcb7062b01fb3d653cffe29a60cc9e36ce05  ./outputs/e012-adoption/c21-bounded_single_point/export.json\n{\n  \"ingest_run_id\": 1,\n  \"match_context_id\": 1,\n  \"result_sha256\": \"50f2902304920057acbf81c45dc9783f504efd10e864bb25609d0fb3835c6faf\",\n  \"sequence_run_id\": 1\n}\n17.12 (Debian 17.12-1.pgdg13+1)"
    },
    {
      "job_id": "20261205T051437Z_fb8841548171_i3523-final-c21-legacy",
      "name": "i3523-final-c21-legacy",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 120.149,
      "log": "[local path]",
      "log_excerpt": "./src/tennis_scene/analytics/db/migrations/env.py:30: SAWarning: Can't validate argument 'dialect_options'; can't locate any SQLAlchemy dialect named 'dialect'\n  context.run_migrations()\n7ae350a6d605546c688f4f7a00b5ca502fe4595147ef54bc89ffacf31064fc81  ./outputs/e012-adoption/c21-legacy/statistics.json\n3bda5f5c9ded28e1b2d6843e04ef2fddabaad4718b3a0e6bc4ae3a6eced8a288  ./outputs/e012-adoption/c21-legacy/ingest.json\n69fa124f0779e88891aa10729ff239ea080a24024fdaa9e4bfd9eb58725c4958  ./outputs/e012-adoption/c21-legacy/export.json\n{\n  \"ingest_run_id\": 1,\n  \"match_context_id\": 1,\n  \"result_sha256\": \"d1ad10bb07aad1e0e2602d11d328a148e470f4a07c625692a18dd7609bb00038\",\n  \"sequence_run_id\": 1\n}\n17.12 (Debian 17.12-1.pgdg13+1)"
    },
    {
      "job_id": "20261205T051437Z_637f01f30257_i3523-final-fixed-records",
      "name": "i3523-final-fixed-records",
      "state": "failed",
      "exit_code": 1,
      "duration_seconds": 131.881,
      "log": "[local path]",
      "log_excerpt": "==================================== ERRORS ====================================\n_ ERROR collecting knowledge/runs/run-meiji-v6-error-propagation/test_assessment_rules.py _\nImportError while importing test module './knowledge/runs/run-meiji-v6-error-propagation/test_assessment_rules.py'.\nTraceback:\nknowledge/runs/run-meiji-v6-error-propagation/test_assessment_rules.py:3: in <module>\nE   ModuleNotFoundError: No module named 'assessment_inputs'\nERROR knowledge/runs/run-meiji-v6-error-propagation/test_assessment_rules.py\n========================= 37 passed, 1 error in 11.32s ========================="
    },
    {
      "job_id": "20261205T051437Z_f4bfe2be25f5_i3523-final-c23-control",
      "name": "i3523-final-c23-control",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 48.716,
      "log": "[local path]",
      "log_excerpt": "Traceback (most recent call last):\n  File \"./knowledge/runs/run-i3449-sequence-error-propagation/control_parity.py\", line 567, in <module>\n  File \"./knowledge/runs/run-i3449-sequence-error-propagation/control_parity.py\", line 563, in main\n  File \"./knowledge/runs/run-i3449-sequence-error-propagation/control_parity.py\", line 444, in compare_controls\n    raise ValueError(\"Unedited C21 projection differs from its fixed hash\")\nValueError: Unedited C21 projection differs from its fixed hash"
    },
    {
      "job_id": "20261205T051437Z_9301534adbf2_i3523-final-prepush",
      "name": "i3523-final-prepush",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 296.274,
      "log": "[local path]",
      "log_excerpt": "tests/unit/utils/configuration/test_audit.py ......                      [ 62%]\ntests/unit/utils/configuration/test_contracts.py ....................... [ 70%]\n.....................                                                    [ 77%]\ntests/e2e/tennis_scene/test_preflight_cli.py .                           [ 77%]\ntests/e2e/skills/test_knowledge_repro_paths.py .                         [ 78%]\ntests/e2e/development/test_license_documents.py ........................ [ 86%]\n.......                                                                  [ 88%]\ntests/e2e/development/test_readme_layout.py ............................ [ 98%]\n.....                                                                    [100%]\n\n======================= 291 passed in 242.82s (0:04:02) ========================\nPre-push pytest exited 0 in 247.00s"
    }
  ]
}
