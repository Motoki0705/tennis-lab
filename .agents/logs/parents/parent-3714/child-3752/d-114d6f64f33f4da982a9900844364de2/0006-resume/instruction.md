## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・PR報告、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261207T145607Z_50f4741cc1aa_issue-3752-final-regression",
      "name": "issue-3752-final-regression",
      "state": "failed",
      "exit_code": 1,
      "duration_seconds": 320.806,
      "log": "[local path]",
      "log_excerpt": "==================================== ERRORS ====================================\n_ ERROR collecting tests/unit/tennis_scene/analytics/point_outcome/test_evaluation.py _\n____ ERROR collecting tests/unit/tennis_scene/analytics/test_statistics.py _____\nERROR tests/unit/tennis_scene/analytics/point_outcome/test_evaluation.py - im...\nERROR tests/unit/tennis_scene/analytics/test_statistics.py - import file mism...\n969 passed, 9 warnings, 2 errors in 243.01s (0:04:03)"
    },
    {
      "job_id": "20261207T145608Z_b8578e5ff098_issue-3752-final-prepush",
      "name": "issue-3752-final-prepush",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 355.748,
      "log": "[local path]",
      "log_excerpt": "..................                                                       [ 76%]\ntests/e2e/skills/test_knowledge_repro_paths.py .                         [ 77%]\ntests/e2e/development/test_precommit.py ...                              [ 77%]\ntests/e2e/agents_ops/test_runtime_generation.py .                        [ 77%]\ntests/e2e/development/test_license_documents.py ........................ [ 83%]\n.......                                                                  [ 85%]\ntests/e2e/development/test_readme_layout.py ............................ [ 92%]\n.....                                                                    [ 93%]\ntests/e2e/development/test_ci_test_lanes.py ............................ [100%]\n\n======================= 418 passed in 350.36s (0:05:50) ========================\nPre-push pytest exited 0 in 355.53s"
    },
    {
      "job_id": "20261207T145608Z_90d87f8a7729_issue-3752-final-v6-and-web",
      "name": "issue-3752-final-v6-and-web",
      "state": "failed",
      "exit_code": 1,
      "duration_seconds": 285.898,
      "log": "[local path]",
      "log_excerpt": "Traceback (most recent call last):\nAssertionError"
    },
    {
      "job_id": "20261207T145724Z_a97304edfa6d_issue-3752-final-browser",
      "name": "issue-3752-final-browser",
      "state": "failed",
      "exit_code": 1,
      "duration_seconds": 429.05,
      "log": "[local path]",
      "log_excerpt": "✔ point references, duplicate IDs and inconsistent missing reasons fail with the field named (4.955248ms)\n✔ a partial shot analysis fails instead of drawing empty charts (16.190275ms)\n✔ panel groups get their own visibility back even when a draw fails (1.163762ms)\n✔ prepareTrajectories rejects caller errors (1.497183ms)\nℹ fail 0\n  ✓  1 [pc] › tests/browser/screens.spec.ts:92:3 › strokes renders without console errors (5.2s)\n[WebServer] ⨯ Error: A mean adopts 89 of 0 rows and holds 7 shots.\n    Error: expect(received).toBeGreaterThan(expected)\n    Error Context: ../../../outputs/issue-3752/v6-browser-results/real-match-an-approved-pla-fbb84-trics-and-rows-from-the-API/error-context.md\n    Error: locator.click: Test timeout of 180000ms exceeded.\n    Error Context: ../../../outputs/issue-3752/v6-browser-results/shot-screens-the-shot-scre-495ff-analysis-or-say-it-has-none/error-context.md\n  2 failed"
    },
    {
      "job_id": "20261207T150044Z_88e80ff6bba1_issue-3752-auto-baseline-api",
      "name": "issue-3752-auto-baseline-api",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 44.5,
      "log": "[local path]",
      "log_excerpt": "    \"body\": {\n      \"detail\": \"metrics_stale\"\n    },\n    \"status\": 409\n  },\n  \"shots\": {\n    \"body\": {\n      \"detail\": \"metrics_stale\"\n    },\n    \"status\": 409\n  }\n}"
    },
    {
      "job_id": "20261207T150518Z_7d3f2e15dd3e_issue-3752-knowledge-repro",
      "name": "issue-3752-knowledge-repro",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 369.323,
      "log": "[local path]",
      "log_excerpt": "sha256=91985acac5a05c7986ec8707199aa4e9472054497ade40ab2c3bf784713675c6\nannotated_sequence 3304 cells 23511 resolved practical samples\nannotated_sequence 3304 cells 39182 resolved practical samples\nsha256=5093d2a5d75c3e34f5c9d6c733a6879b1486eb75f25bf8072cd584d92de4057b\nsha256=d9c213f1a0ba27a565ca8c43d3e34a832067d79c5997856b034e5f6b6b14879d\nsha256=a2ca175f71c108f90e210f7233a1a26f02ca87b6c31a0abea30edca2d5d1f9a9\nsha256=ffd4b9b5d63bf1a650b720a506ed51f0cb96e2c1c8626a891e5062ed377591ed\nsha256=9a92d2e96e7fc47d3766326488630d0e809cde9467e35f29c3ea7297853d07cf\nsha256=46184df177416e6c6b98f6220ae6411861b9825abf5f4d7223bc0e592e6ab66a\nauto 3344 cells 2806 resolved practical samples\nauto 3344 cells 18956 resolved practical samples\n10,060 strict cells, three audits and practical comparisons match the recorded digests"
    },
    {
      "job_id": "20261207T150532Z_cf24fa19e902_issue-3752-knowledge-checks",
      "name": "issue-3752-knowledge-checks",
      "state": "failed",
      "exit_code": 1,
      "duration_seconds": 21.972,
      "log": "[local path]",
      "log_excerpt": "ERROR: summary.md has 20055 characters (budget 20000); keep only current judgements and move settled history into group nodes\n915 nodes (857 run, 58 group) in [local path] — 1 error(s), 0 warning(s)."
    }
  ]
}
