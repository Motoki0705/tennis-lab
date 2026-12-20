## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・PR報告、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261220T065820Z_1646aa7cce5e_tl4839-pg-72343a8c7",
      "name": "tl4839-pg-72343a8c7",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 125.343,
      "log": "[local path]",
      "log_excerpt": "5.21s call     src/tennis_web/tests/test_sequence_api.py::test_annotated_sequence_uses_estimated_score_even_when_strict_is_newer\n1.33s call     tests/integration/tennis_scene/analytics/test_postgres.py::test_positioning_upgrade_from_0012_preserves_existing_analytics_rows\n0.07s teardown src/tennis_web/tests/test_sequence_api.py::test_verify_match_selects_each_receipt_with_both_readings_saved\n0.07s teardown src/tennis_web/tests/test_sequence_api.py::test_reviewed_sequence_serves_the_same_point_as_analytics[linked_point]\n0.07s setup    src/tennis_web/tests/test_sequence_api.py::test_verify_match_selects_each_receipt_with_both_readings_saved\n0.07s teardown tests/integration/tennis_scene/analytics/test_postgres.py::test_positioning_upgrade_from_0012_preserves_existing_analytics_rows\n0.02s setup    src/tennis_web/tests/test_sequence_api.py::test_reviewed_sequence_serves_the_same_point_as_analytics[two_openings_one_hold]\n0.02s setup    src/tennis_web/tests/test_sequence_api.py::test_reviewed_sequence_serves_the_same_point_as_analytics[server_conflict]\n0.02s setup    src/tennis_web/tests/test_sequence_api.py::test_read_api_selects_c16_by_each_matches_digest\n0.02s setup    src/tennis_web/tests/test_sequence_api.py::test_reviewed_sequence_serves_the_same_point_as_analytics[linked_point]\n=================== 7 passed, 1 warning in 102.72s (0:01:42) ===================\ndedicated DB cleanup checked"
    },
    {
      "job_id": "20261220T065820Z_3fef93e14213_tl4839-tests-72343a8c7",
      "name": "tl4839-tests-72343a8c7",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 429.081,
      "log": "[local path]",
      "log_excerpt": "ℹ fail 0"
    },
    {
      "job_id": "20261220T065820Z_74e0d74137ca_tl4839-accept-72343a8c7",
      "name": "tl4839-accept-72343a8c7",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 1043.96,
      "log": "[local path]",
      "log_excerpt": "strict 9b3ba532b4594d5b745f8c012f309cbf1bdcdeaa402dae05b3ab258fef72b0b4 True\nstrict all fields except generation match 3412\nprotected 69 score and identity, 26 endings, 10 unknowns, 3 roles all equal\nends {2: 19, 7: 90, 10: 128, 12: 164, 20: 275, 25: 351, 31: 452, 34: 471, 36: 535, 40: 575, 42: 601, 53: 739, 63: 857, 68: 904}\ngroup sizes Counter({'none': 2860, 'p36': 150, 'low': 118, 'serve': 84, 'role': 77, 'position': 36, 'out': 30, 'loss': 28, 'missing': 15, 'p7': 14})\nchanged 117 Counter({'position': 36, 'out': 30, 'loss': 28, 'serve': 23})\npreserved groups and original unheld cells 3295\nunheld by group Counter({'position': 36, 'out': 30, 'serve': 12})\nstatus Counter({('partial', 'complete'): 66, ('partial', 'partial'): 31, ('unavailable', 'unavailable'): 16, ('unavailable', 'complete'): 4})\nscalar changes Counter({'position': 35})\npractical changes Counter({'position': 35, 'out': 24, 'serve': 6})\ndedicated DB cleanup checked"
    }
  ]
}
