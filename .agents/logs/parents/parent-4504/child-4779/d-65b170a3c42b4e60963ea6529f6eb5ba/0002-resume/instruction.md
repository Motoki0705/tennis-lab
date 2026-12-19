## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・PR報告、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261219T143121Z_28ea2fa6859b_tl4779-match-565ef6e4e",
      "name": "tl4779-match-565ef6e4e",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 1594.933,
      "log": "[local path]",
      "log_excerpt": "vice_box_geometry': 3, 'use_center_course': 3, 'extrapolate_last_flight': 2, 'project_to_diagonal_half': 2, 'opponent_half_geometry': 2, 'nearest_stable_roster': 2, 'out_call_followed_by_serve': 1, 'prefer_opponent_reply': 1, 'use_annotated_ground_contact': 1, 'clip_serve_order': 1, 'first_adopted_bounce': 1, 'own_court_bounce_failure': 1, 'exclude_disputed_landing': 1, 'count_probable_serve': 1})"
    },
    {
      "job_id": "20261219T143121Z_718947460bcb_tl4779-tests-565ef6e4e",
      "name": "tl4779-tests-565ef6e4e",
      "state": "failed",
      "exit_code": 1,
      "duration_seconds": 2085.444,
      "log": "[local path]",
      "log_excerpt": "FAILED tests/integration/tennis_scene/analytics/test_postgres.py::test_cli_query_and_scoped_exports_agree_with_the_persisted_rows\n=========== 1 failed, 1115 passed, 27 warnings in 266.69s (0:04:26) ============\nTraceback (most recent call last):\n    raise RuntimeError(label)\nRuntimeError: analytics-pytest"
    },
    {
      "job_id": "20261219T143122Z_b89dd518b7f0_tl4779-prepush-565ef6e4e",
      "name": "tl4779-prepush-565ef6e4e",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 514.53,
      "log": "[local path]",
      "log_excerpt": "...............................                                          [ 60%]\ntests/unit/utils/configuration/test_audit.py ......                      [ 62%]\ntests/unit/utils/configuration/test_contracts.py ....................... [ 70%]\n.....................                                                    [ 77%]\ntests/e2e/tennis_scene/test_preflight_cli.py .                           [ 77%]\ntests/e2e/development/test_license_documents.py ........................ [ 86%]\n.......                                                                  [ 88%]\ntests/e2e/development/test_readme_layout.py ............................ [ 98%]\n.....                                                                    [100%]\n\n================= 289 passed, 6 warnings in 505.29s (0:08:25) ==================\nPre-push pytest exited 0 in 514.18s"
    }
  ]
}
