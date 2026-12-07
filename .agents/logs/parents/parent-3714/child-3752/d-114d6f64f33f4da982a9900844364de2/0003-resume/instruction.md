## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・PR報告、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261207T132711Z_b69d8c194644_issue-3752-production-strict-v6",
      "name": "issue-3752-production-strict-v6",
      "state": "failed",
      "exit_code": 1,
      "duration_seconds": 108.938,
      "log": "[local path]",
      "log_excerpt": "Traceback (most recent call last):\nAssertionError"
    },
    {
      "job_id": "20261207T132711Z_0e33200126b6_issue-3752-production-ledger-audit",
      "name": "issue-3752-production-ledger-audit",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 137.593,
      "log": "[local path]",
      "log_excerpt": "sha256=8adaa009392b7f361d8a5adb7a432e3211bb83cd6c757f12a4f3ac7a53cf814e\nsha256=6245f4b14a3fc4a9bb8618de5d07803ace318d88bf90a874fcd08b8de6c28129\nsha256=0849dce5c4b63d6b75a15ad72ecb6dd53384cd318b10fe9df2c0601dc300be86\nsha256=9db04076faccd3878982a701094516c104481178595e46e921d29e2cdd220238\nsha256=4adf35fd1e2ba7a827374e4f51cdec916fb50318aa3897e7900cf567a1312bb7\nauto\nsha256=1e30f41500deef1edb2749c7540bb4fcd1de6ceedec9f51b393cff9051ba7216\nsha256=0b2c0adaa8f7c00815d08b1b6c2415e5299d42531918648bbf0f937c5a16cf49\nsha256=907d41193aaecabe4b4fc5219eb0277789412217d9409d02df4896a6037800c1\nsha256=37245d6737717edf92c4fb0e1067d26744e2104de7568ed44b698f45312fbee4\nsha256=3cbb002e3f14bb47ace4352b7dafd512d1adce99d650d147e196e59bdf96e53a\nsha256=84be8c0b3fd885e43400e07330c8897c6fed276d371725bad8784af97d62fe7b"
    },
    {
      "job_id": "20261207T132711Z_ac2aa08cfbb1_issue-3752-strict-ledger-regression",
      "name": "issue-3752-strict-ledger-regression",
      "state": "failed",
      "exit_code": 1,
      "duration_seconds": 225.6,
      "log": "[local path]",
      "log_excerpt": "E   KeyError: 'owner_team_id'\nE   AssertionError: assert ('B', None) == ('B', 'other')\n    raise ValueError(\"The selected scope has no reviewed sequence binding\")\nE   ValueError: The selected scope has no reviewed sequence binding\nE   AssertionError: assert ('B', None) == ('B', 'other')\nFAILED tests/unit/tennis_scene/analytics/outcome_gt/test_auto_boundary.py::test_auto_entries_exist_and_never_import_the_outcome_gt\nFAILED tests/integration/tennis_scene/analytics/test_auto_postgres.py::test_model_stream_is_registered_in_its_own_input_scope\nFAILED tests/integration/tennis_scene/analytics/test_reviewed_sequence_statistics.py::test_reviewed_winners_reach_s3_pairs_players_and_conditioned_rates\nFAILED src/tennis_web/tests/test_sequence_api.py::test_reviewed_sequence_serves_the_same_point_as_analytics[linked_point]\nFAILED src/tennis_web/tests/test_sequence_api.py::test_reviewed_sequence_serves_the_same_point_as_analytics[two_openings_one_hold]\nFAILED src/tennis_web/tests/test_sequence_api.py::test_reviewed_sequence_serves_the_same_point_as_analytics[server_conflict]\n============ 6 failed, 985 passed, 9 warnings in 219.96s (0:03:39) ============="
    }
  ]
}
