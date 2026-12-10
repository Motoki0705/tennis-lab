## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・PR報告、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261209T165802Z_02b542febdb1_issue-4033-generated-match",
      "name": "issue-4033-generated-match",
      "state": "failed",
      "exit_code": 1,
      "duration_seconds": 15.758,
      "log": "[local path]",
      "log_excerpt": "Traceback (most recent call last):\n    raise ValueError(f\"Expected {expected} for {job.name}, observed {result.returncode}\")\nValueError: Expected 3 for review-wait, observed 1"
    },
    {
      "job_id": "20261209T165802Z_aa57441ef3e8_issue-4033-stacked-match001-parity",
      "name": "issue-4033-stacked-match001-parity",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 565.396,
      "log": "[local path]",
      "log_excerpt": "candidate: exit=0 seconds=343.79\ncontrol-build: exit=0 seconds=193.853\n32e16befce1ba258e49fe2a0649ff908fd3\", \"legacy_shell_head\": \"bcab635e12e22890027052c3a77a46418d8596e9\", \"legacy_shell_sha256\": \"57a7220bf55f148c2cacfa999f6006233bcd2264e532c2d49bff8d64e395a3b5\", \"match\": {\"SHA256SUMS\": \"e73d4ce5b4ce3f08ea5de0cd0d951f2641c2ce80f343527f0f98ffcff95cd390\", \"manifest.json\": \"d2814e8bcf0b7918a311b9922df2e884783fad0b1f136127a6615d3ebe948e2d\"}, \"rows\": 10198, \"tables\": 32}\nDedicated parity resources removed; original match checksums unchanged."
    },
    {
      "job_id": "20261209T165802Z_f3b3a15fd2dd_issue-4033-stacked-verification",
      "name": "issue-4033-stacked-verification",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 348.564,
      "log": "[local path]",
      "log_excerpt": "tests/unit/utils/configuration/test_audit.py ......                      [ 59%]\ntests/unit/utils/configuration/test_contracts.py ....................... [ 68%]\n.....................                                                    [ 76%]\ntests/e2e/tennis_scene/test_preflight_cli.py .                           [ 76%]\ntests/e2e/development/test_license_documents.py ........................ [ 85%]\n.......                                                                  [ 87%]\ntests/e2e/development/test_readme_layout.py ............................ [ 98%]\n.....                                                                    [100%]\n\n======================= 272 passed in 243.63s (0:04:03) ========================\nPre-push pytest exited 0 in 248.22s\npytest exit=0, postgres test exit=0, prepush exit=0"
    }
  ]
}
