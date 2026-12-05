## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・CI待ち、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261205T140224Z_7386beb602aa_v6-3610-round1",
      "name": "v6-3610-round1",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 217.115,
      "log": "[local path]",
      "log_excerpt": "      \"serveType\": {\n        \"serve_overhead\": 78,\n        \"serve_underhand\": 15,\n        \"unavailable\": 1\n      }\n    },\n    \"trajectories_served\": 91,\n    \"value_kinds\": {\n      \"reference\": 48\n    }\n  }\n}"
    },
    {
      "job_id": "20261205T140224Z_b2ded688aa99_prepush-3610-round1",
      "name": "prepush-3610-round1",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 302.97,
      "log": "[local path]",
      "log_excerpt": "..............................                                           [ 60%]\ntests/unit/utils/configuration/test_audit.py ......                      [ 62%]\ntests/unit/utils/configuration/test_contracts.py ....................... [ 70%]\n.....................                                                    [ 77%]\ntests/e2e/tennis_scene/test_preflight_cli.py .                           [ 77%]\ntests/e2e/development/test_license_documents.py ........................ [ 86%]\n.......                                                                  [ 88%]\ntests/e2e/development/test_readme_layout.py ............................ [ 98%]\n.....                                                                    [100%]\n\n======================= 290 passed in 297.74s (0:04:57) ========================\nPre-push pytest exited 0 in 302.78s"
    }
  ]
}
