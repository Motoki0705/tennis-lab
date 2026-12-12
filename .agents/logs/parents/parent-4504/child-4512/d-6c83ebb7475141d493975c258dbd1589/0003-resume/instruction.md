## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・PR報告、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261212T180405Z_f280bb1ed6a5_p4512-summary-prepush",
      "name": "p4512-summary-prepush",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 460.677,
      "log": "[local path]",
      "log_excerpt": "..............................                                           [ 58%]\ntests/unit/utils/configuration/test_audit.py ......                      [ 60%]\ntests/unit/utils/configuration/test_contracts.py ....................... [ 68%]\n.....................                                                    [ 76%]\ntests/e2e/tennis_scene/test_preflight_cli.py .                           [ 76%]\ntests/e2e/development/test_license_documents.py ........................ [ 85%]\n.......                                                                  [ 88%]\ntests/e2e/development/test_readme_layout.py ............................ [ 98%]\n.....                                                                    [100%]\n\n======================= 275 passed in 294.35s (0:04:54) ========================\nPre-push pytest exited 0 in 301.01s"
    },
    {
      "job_id": "20261212T180406Z_8c06107a2440_p4512-summary-web",
      "name": "p4512-summary-web",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 340.492,
      "log": "[local path]",
      "log_excerpt": "0.00s teardown src/tennis_web/tests/test_demo_analytics_rules.py::test_cell_matches_the_table[an error rate counts the same shots as the miss rate]\n0.00s call     src/tennis_web/tests/test_demo_analytics_rules.py::test_outcome_matches_the_table[an annotated net stop confirms only a net error]\n0.00s setup    src/tennis_web/tests/test_demo_analytics_rules.py::test_outcome_matches_the_table[an annotated net stop confirms only a net error]\n0.00s teardown src/tennis_web/tests/test_demo_analytics_rules.py::test_outcome_matches_the_table[an annotated net stop confirms only a net error]"
    }
  ]
}
