## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・PR報告、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261212T175211Z_6c1d60889a13_p4512-prepush",
      "name": "p4512-prepush",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 577.913,
      "log": "[local path]",
      "log_excerpt": "..............................                                           [ 58%]\ntests/unit/utils/configuration/test_audit.py ......                      [ 60%]\ntests/unit/utils/configuration/test_contracts.py ....................... [ 68%]\n.....................                                                    [ 76%]\ntests/e2e/tennis_scene/test_preflight_cli.py .                           [ 76%]\ntests/e2e/development/test_license_documents.py ........................ [ 85%]\n.......                                                                  [ 88%]\ntests/e2e/development/test_readme_layout.py ............................ [ 98%]\n.....                                                                    [100%]\n\n======================= 275 passed in 288.51s (0:04:48) ========================\nPre-push pytest exited 0 in 293.92s"
    },
    {
      "job_id": "20261212T175212Z_210323125fbb_p4512-web",
      "name": "p4512-web",
      "state": "failed",
      "exit_code": 1,
      "duration_seconds": 306.683,
      "log": "[local path]",
      "log_excerpt": "0.00s setup    src/tennis_web/tests/test_demo_analytics_rules.py::test_cell_matches_the_table[an error rate counts the same shots as the miss rate]\n0.00s call     src/tennis_web/tests/test_demo_analytics_rules.py::test_outcome_matches_the_table[an annotated net stop confirms only a net error]\n0.00s teardown src/tennis_web/tests/test_demo_analytics_rules.py::test_cell_matches_the_table[an error rate counts the same shots as the miss rate]\n0.00s setup    src/tennis_web/tests/test_demo_analytics_rules.py::test_outcome_matches_the_table[an annotated net stop confirms only a net error]\n0.00s teardown src/tennis_web/tests/test_demo_analytics_rules.py::test_outcome_matches_the_table[an annotated net stop confirms only a net error]\nFAILED src/tennis_web/tests/test_read_api.py::test_read_api_uses_saved_generation_and_resolves_ends\n================== 1 failed, 136 passed in 148.84s (0:02:28) ==================="
    },
    {
      "job_id": "20261212T175212Z_dd9fc5b10c95_p4512-browser",
      "name": "p4512-browser",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 515.555,
      "log": "[local path]",
      "log_excerpt": "  ✓   3 [pc] › tests/browser/screens.spec.ts:92:3 › court renders without console errors (2.2s)\n  ✓   4 [pc] › tests/browser/screens.spec.ts:92:3 › strokes renders without console errors (3.7s)\n  ✓   5 [pc] › tests/browser/screens.spec.ts:92:3 › zones renders without console errors (2.0s)\n  ✓   6 [pc] › tests/browser/screens.spec.ts:92:3 › positions renders without console errors (2.2s)\n  ✓   7 [pc] › tests/browser/screens.spec.ts:92:3 › points renders without console errors (1.8s)\n  ✓  25 [sp] › tests/browser/screens.spec.ts:92:3 › list renders without console errors (1.4s)\n  ✓  26 [sp] › tests/browser/screens.spec.ts:92:3 › summary renders without console errors (3.1s)\n  ✓  27 [sp] › tests/browser/screens.spec.ts:92:3 › court renders without console errors (2.2s)\n  ✓  28 [sp] › tests/browser/screens.spec.ts:92:3 › strokes renders without console errors (2.7s)\n  ✓  29 [sp] › tests/browser/screens.spec.ts:92:3 › zones renders without console errors (2.0s)\n  ✓  30 [sp] › tests/browser/screens.spec.ts:92:3 › positions renders without console errors (1.8s)\n  ✓  31 [sp] › tests/browser/screens.spec.ts:92:3 › points renders without console errors (1.5s)"
    }
  ]
}
