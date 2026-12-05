## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・CI待ち、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261205T140740Z_f07916b7d24c_positioning-review1-v6",
      "name": "positioning-review1-v6",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 382.956,
      "log": "[local path]",
      "log_excerpt": "    \"net_error\": {\n    \"net_error\": 8,"
    },
    {
      "job_id": "20261205T140740Z_d154f491dbd5_positioning-review1-regression",
      "name": "positioning-review1-regression",
      "state": "failed",
      "exit_code": 1,
      "duration_seconds": 94.767,
      "log": "[local path]",
      "log_excerpt": "=================================== FAILURES ===================================\n        with pytest.raises(ValueError, match=\"differs from the fixed projection\"):\n                with pytest.raises(IntegrityError), connection.begin_nested():\nE       AssertionError: assert {'conditional...in_rate', ...} == {'conditional...in_rate', ...}\ntests/integration/tennis_scene/analytics/test_sequence_postgres.py:851: AssertionError\nE       AssertionError: assert 'Shot analysis snapshots require analytics revision 0011' in 'analytics: Serve analysis snapshots require analytics revision 0012\\n'\ntests/integration/tennis_scene/analytics/test_statistics_postgres.py:417: AssertionError\nFAILED tests/integration/tennis_scene/analytics/test_sequence_postgres.py::test_sequence_upgrade_replays_candidates_and_traces_a_held_point\nFAILED tests/integration/tennis_scene/analytics/test_statistics_postgres.py::test_geometry_reference_generation_persists_and_reads_s4_row_ids\n============= 2 failed, 274 passed, 5 warnings in 90.91s (0:01:30) ============="
    },
    {
      "job_id": "20261205T140740Z_27f628dc8584_positioning-review1-prepush",
      "name": "positioning-review1-prepush",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 262.6,
      "log": "[local path]",
      "log_excerpt": "..............................                                           [ 60%]\ntests/unit/utils/configuration/test_audit.py ......                      [ 62%]\ntests/unit/utils/configuration/test_contracts.py ....................... [ 70%]\n.....................                                                    [ 77%]\ntests/e2e/tennis_scene/test_preflight_cli.py .                           [ 77%]\ntests/e2e/development/test_license_documents.py ........................ [ 86%]\n.......                                                                  [ 88%]\ntests/e2e/development/test_readme_layout.py ............................ [ 98%]\n.....                                                                    [100%]\n\n======================= 290 passed in 257.42s (0:04:17) ========================\nPre-push pytest exited 0 in 262.41s"
    }
  ]
}
