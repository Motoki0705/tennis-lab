## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・PR報告、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261209T004138Z_aabf9e63a4c0_issue-4033-match001-parity-v2",
      "name": "issue-4033-match001-parity-v2",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 568.719,
      "log": "[local path]",
      "log_excerpt": "candidate: exit=0 seconds=352.737\ncontrol-build: exit=0 seconds=186.313\nd8fa9bf5553a8c5334d4e45b24e8fc2e807\", \"legacy_shell_head\": \"906d7cd1b83a6313aeee9d83005fb5b1a23a8f96\", \"legacy_shell_sha256\": \"57a7220bf55f148c2cacfa999f6006233bcd2264e532c2d49bff8d64e395a3b5\", \"match\": {\"SHA256SUMS\": \"e73d4ce5b4ce3f08ea5de0cd0d951f2641c2ce80f343527f0f98ffcff95cd390\", \"manifest.json\": \"d2814e8bcf0b7918a311b9922df2e884783fad0b1f136127a6615d3ebe948e2d\"}, \"rows\": 10198, \"tables\": 32}\nDedicated parity resources removed; original match checksums unchanged."
    },
    {
      "job_id": "20261209T004138Z_b9d5528b36d6_issue-4033-managed-synthetic-v2",
      "name": "issue-4033-managed-synthetic-v2",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 336.618,
      "log": "[local path]",
      "log_excerpt": "no-review: exit=3 seconds=95.37\nderive-on-test: exit=3 seconds=73.35\nannotated: exit=0 seconds=74.52\nreviewed-resume: exit=0 seconds=77.37\nreviewed-reuse: exit=0 seconds=5.06\nchanged-score: exit=1 seconds=5.33\n{\"mode\":\"reviewed_sequence\",\"clip_count\":3,\"cell_status_counts\":{\"unavailable\":2562},\"fact_policy_selection\":\"strict\",\"fact_policy_sha256\":null}\n{\"mode\":\"annotated_sequence\",\"clip_count\":3,\"cell_status_counts\":{\"unavailable\":2454},\"fact_policy_selection\":\"strict\",\"fact_policy_sha256\":null}"
    },
    {
      "job_id": "20261209T004138Z_209ea64c3881_issue-4033-unit-and-conventions-v2",
      "name": "issue-4033-unit-and-conventions-v2",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 366.272,
      "log": "[local path]",
      "log_excerpt": "tests/unit/utils/configuration/test_audit.py ......                      [ 59%]\ntests/unit/utils/configuration/test_contracts.py ....................... [ 68%]\n.....................                                                    [ 76%]\ntests/e2e/tennis_scene/test_preflight_cli.py .                           [ 76%]\ntests/e2e/development/test_license_documents.py ........................ [ 85%]\n.......                                                                  [ 87%]\ntests/e2e/development/test_readme_layout.py ............................ [ 98%]\n.....                                                                    [100%]\n\n======================= 272 passed in 298.60s (0:04:58) ========================\nPre-push pytest exited 0 in 303.46s\npytest exit=0, prepush exit=0"
    }
  ]
}
